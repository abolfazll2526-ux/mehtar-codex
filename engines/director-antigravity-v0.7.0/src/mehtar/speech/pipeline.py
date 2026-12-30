"""Phase 2 end-to-end Persian speech intelligence benchmark and artifact pipeline.

Includes per-step atomic JSON checkpointing under `<out_dir>/_cache/` so long
CPU-only runs are resumable and survive interruption cleanly.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..benchmark import collect_host_profile, read_proc_rss_mb
from ..hashing import sha256_file
from ..schema_validate import assert_valid_document
from . import PHASE2_VERSION
from .align import align_segments_persian, load_persian_align_model
from .asr import load_faster_whisper_model, transcribe_file_faster_whisper
from .events import detect_speech_events
from .evidence import extract_frame_png, extract_wav_snippet
from .export import (
    build_srt,
    render_phase2_report_fa,
    write_ground_truth_review_csv,
    write_json,
    write_transcript_txt,
)
from .frame_mapper import load_source_frame_map
from .persian_text import (
    classify_word_flags,
    count_token_differences,
    normalize_persian_display,
)
from .vad import run_silero_vad_onnx


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)


def _aggregate_delta_stats(word_lists: list[dict[str, Any]]) -> dict[str, Any]:
    starts = [abs(float(w["start_delta_vs_asr_ms"])) for w in word_lists if w.get("start_delta_vs_asr_ms") is not None]
    ends = [abs(float(w["end_delta_vs_asr_ms"])) for w in word_lists if w.get("end_delta_vs_asr_ms") is not None]

    def stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "median_ms": None, "p95_ms": None, "max_ms": None, "mean_ms": None}
        arr = np.array(vals, dtype=np.float64)
        return {
            "count": int(arr.size),
            "median_ms": round(float(np.median(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "max_ms": round(float(np.max(arr)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
        }

    return {"abs_start_delta_ms": stats(starts), "abs_end_delta_ms": stats(ends)}


def _read_cache(path: Path) -> Any | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _attach_evidence(
    sources_by_id: dict[str, dict[str, Any]],
    events: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    out_dir: Path,
    max_per_source: int = 8,
    pad_ms: float = 250.0,
) -> list[dict[str, Any]]:
    """Extract real WAV snippets and matching video frame PNGs for priority events."""
    evidence_index: list[dict[str, Any]] = []
    priority_types = {
        "possible_offcamera_voice_candidate": 1,
        "possible_overlap_or_acoustic_shift_candidate": 2,
        "countdown_or_crew_cue_candidate": 3,
        "repetition_or_stutter_candidate": 4,
        "phrase_restart_candidate": 4,
        "pause_long": 5,
        "pause_medium": 6,
        "possible_breath_candidate": 7,
        "low_confidence_or_uncertain_word": 8,
        "important_name_number_or_claim_review": 9,
        "hesitation_filler_candidate": 10,
        "pause_short": 11,
    }

    ev_by_src: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        if ev["event_type"] == "unaligned_word_timing":
            continue
        ev_by_src.setdefault(ev["source_id"], []).append(ev)

    audio_dir = out_dir / "evidence" / "audio"
    frame_dir = out_dir / "evidence" / "frames"

    for src_id, src_info in sources_by_id.items():
        wav_path = Path(src_info["audio_16k"]["path"])
        vid_path = Path(src_info["path"])
        src_segs = [s for s in segments if s["source_id"] == src_id]
        if src_segs:
            seg = src_segs[0]
            eid = f"EV_{src_id}_SEG001"
            seg["evidence_id"] = eid
            wav_meta = extract_wav_snippet(wav_path, audio_dir / f"{eid}.wav", seg["start_sec"], seg["end_sec"], pad_ms=pad_ms)
            png_path = extract_frame_png(vid_path, frame_dir / f"{eid}_f{seg['start_frame']:04d}.png", seg["start_frame"])
            evidence_index.append(
                {
                    "evidence_id": eid,
                    "source_id": src_id,
                    "linked_type": "speech_segment",
                    "event_type": "speech_segment_sample",
                    "frame_index": seg["start_frame"],
                    "png_path": png_path,
                    **wav_meta,
                }
            )

        cands = sorted(
            ev_by_src.get(src_id, []),
            key=lambda e: (priority_types.get(e["event_type"], 50), e["start_sec"]),
        )[:max_per_source]

        for idx, ev in enumerate(cands, start=1):
            eid = f"EV_{src_id}_{idx:03d}"
            ev["evidence_id"] = eid
            mid_frame = (int(ev["start_frame"]) + int(ev["end_frame_exclusive"]) - 1) // 2
            wav_meta = extract_wav_snippet(wav_path, audio_dir / f"{eid}.wav", ev["start_sec"], ev["end_sec"], pad_ms=pad_ms)
            png_path = extract_frame_png(vid_path, frame_dir / f"{eid}_f{mid_frame:04d}.png", mid_frame)
            evidence_index.append(
                {
                    "evidence_id": eid,
                    "source_id": src_id,
                    "linked_type": "speech_event",
                    "linked_event_id": ev["event_id"],
                    "event_type": ev["event_type"],
                    "frame_index": mid_frame,
                    "png_path": png_path,
                    **wav_meta,
                }
            )

    return evidence_index


def run_phase2_speech_pipeline(
    manifest_path: Path,
    config_path: Path,
    out_dir: Path,
    schemas_dir: Path | None = None,
    step: str = "all",
) -> dict[str, Any]:
    """Execute Phase 2 Persian speech intelligence benchmark & exports.

    `step` controls checkpointed execution:
    - 'vad': run Silero VAD + margin ablation only
    - 'small': run Faster-Whisper small + WhisperX Persian alignment
    - 'medium_full': run Faster-Whisper medium (full_clip)
    - 'medium_vad_align': run Faster-Whisper medium (VAD-padded) + WhisperX alignment on medium full
    - 'export': assemble all required artifacts, evidence, CSV, SRT, and Persian report
    - 'all': execute all missing steps in order
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Phase 1 manifest not found: {manifest_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Guardrail checks against accidental policy violations.
    if cfg.get("allow_pyannote") or cfg.get("allow_gated_models"):
        raise ValueError("Phase 2 policy forbids Pyannote/gated models without explicit owner approval.")
    if cfg.get("allow_gemini_as_reference"):
        raise ValueError("Phase 2 policy forbids using Gemini reanalysis as ground truth.")

    sources = manifest["sources"]
    sources_by_id = {s["source_id"]: s for s in sources}
    for s in sources:
        if sha256_file(Path(s["path"])) != s["sha256"]:
            raise RuntimeError(f"Source file hash drift detected before Phase 2 for {s['source_id']}")

    total_audio_dur = round(
        sum(float(s["audio_16k"]["duration_sec"]) for s in sources if s.get("audio_16k")),
        4,
    )
    host_profile = collect_host_profile()
    now_utc = datetime.now(timezone.utc).isoformat()

    vad_cfg = cfg["vad"]
    asr_cfg = cfg["asr"]
    align_cfg = cfg["alignment"]
    raw_temp = asr_cfg.get("temperature", [0.0, 0.2, 0.4, 0.6])
    cr_thr = float(asr_cfg.get("compression_ratio_threshold", 2.2))
    lp_thr = float(asr_cfg.get("log_prob_threshold", -1.0))
    ns_thr = float(asr_cfg.get("no_speech_threshold", 0.6))
    rep_pen = float(asr_cfg.get("repetition_penalty", 1.05))
    cpu_threads = int(cfg.get("cpu_threads", 4))

    def _run_vad_if_needed() -> dict[str, Any]:
        cached = _read_cache(cache_dir / "vad.json")
        if cached is not None:
            return cached
        import torch
        torch.set_num_threads(cpu_threads)
        vad_by_source: dict[str, Any] = {}
        t0 = time.perf_counter()
        for s in sources:
            sid = s["source_id"]
            vad_by_source[sid] = run_silero_vad_onnx(
                wav_path=Path(s["audio_16k"]["path"]),
                threshold=float(vad_cfg["threshold"]),
                min_speech_duration_ms=int(vad_cfg["min_speech_duration_ms"]),
                min_silence_duration_ms=int(vad_cfg["min_silence_duration_ms"]),
                margin_ablation_ms=tuple(int(x) for x in vad_cfg["margin_ablation_ms"]),
                default_margin_ms=int(vad_cfg["default_margin_ms"]),
                merge_gap_ms=int(vad_cfg["merge_gap_ms"]),
            )
        doc = {
            "vad_wall_sec": round(time.perf_counter() - t0, 4),
            "peak_rss_mb": _peak_rss_mb(),
            "vad_by_source": vad_by_source,
        }
        write_json(doc, cache_dir / "vad.json")
        print(f"[phase2] VAD cached ({doc['vad_wall_sec']}s, rss={doc['peak_rss_mb']}MB)", file=sys.stderr, flush=True)
        return doc

    def _run_asr_pass(mid: str, vad_by_source: dict[str, Any] | None, tag: str) -> dict[str, Any]:
        cpath = cache_dir / f"asr_{mid}_{tag}.json"
        cached = _read_cache(cpath)
        if cached is not None:
            return cached
        t_m0 = time.perf_counter()
        print(f"[phase2] Loading faster-whisper '{mid}' INT8 ({tag})...", file=sys.stderr, flush=True)
        fw_model = load_faster_whisper_model(mid, cpu_threads=cpu_threads)
        model_load_sec = round(time.perf_counter() - t_m0, 4)
        per_src: dict[str, Any] = {}
        wall = 0.0
        for s in sources:
            sid = s["source_id"]
            vad_chunks = None
            if vad_by_source is not None:
                vad_chunks = [
                    (seg["start_sec"], seg["end_sec"])
                    for seg in vad_by_source[sid]["padded_segments"]
                ] or None
            res = transcribe_file_faster_whisper(
                model=fw_model,
                model_id=mid,
                wav_path=Path(s["audio_16k"]["path"]),
                language=str(asr_cfg["language"]),
                beam_size=int(asr_cfg["beam_size"]),
                best_of=int(asr_cfg["best_of"]),
                temperature=raw_temp,
                compression_ratio_threshold=cr_thr,
                log_prob_threshold=lp_thr,
                no_speech_threshold=ns_thr,
                repetition_penalty=rep_pen,
                condition_on_previous_text=bool(asr_cfg["condition_on_previous_text"]),
                vad_segments=vad_chunks,
            )
            per_src[sid] = res
            wall += float(res["wall_sec"])
            print(f"[phase2]   {mid} {tag} {sid}: {len(res['words'])}w in {res['wall_sec']}s (rtf={res['rtf']}, rss={read_proc_rss_mb()}MB)", file=sys.stderr, flush=True)
        doc = {
            "model_id": mid,
            "tag": tag,
            "model_load_sec": model_load_sec,
            "wall_sec": round(wall, 4),
            "rtf": round(wall / total_audio_dur, 4) if total_audio_dur > 0 else None,
            "peak_rss_mb": _peak_rss_mb(),
            "per_source": per_src,
        }
        del fw_model
        write_json(doc, cpath)
        return doc

    def _run_align_pass(mid: str, asr_doc: dict[str, Any], tag: str = "full") -> dict[str, Any]:
        cpath = cache_dir / f"align_{mid}_{tag}.json"
        cached = _read_cache(cpath)
        if cached is not None:
            return cached
        import torch
        torch.set_num_threads(cpu_threads)
        t0 = time.perf_counter()
        align_model = None
        align_metadata: dict[str, Any] = {}
        load_err: str | None = None
        try:
            align_model, align_metadata = load_persian_align_model(
                model_name=align_cfg["model_name"],
                language_code=align_cfg["language_code"],
                device="cpu",
            )
        except Exception as exc:
            load_err = f"{type(exc).__name__}: {exc}"
        load_sec = round(time.perf_counter() - t0, 4)

        per_src_al: dict[str, Any] = {}
        al_wall = 0.0
        if align_model is not None:
            for s in sources:
                sid = s["source_id"]
                al_res = align_segments_persian(
                    asr_result=asr_doc["per_source"][sid],
                    wav_path=Path(s["audio_16k"]["path"]),
                    align_model=align_model,
                    align_metadata=align_metadata,
                    device="cpu",
                )
                per_src_al[sid] = al_res
                al_wall += float(al_res["wall_sec"])
                print(f"[phase2]   align {mid}({tag}) {sid}: al={al_res['aligned_word_count']} est={al_res['estimated_word_count']} in {al_res['wall_sec']}s", file=sys.stderr, flush=True)
        doc = {
            "model_id": mid,
            "tag": tag,
            "alignment_model_name": align_cfg["model_name"],
            "loaded": align_model is not None,
            "load_sec": load_sec,
            "load_error": load_err,
            "align_wall_sec": round(al_wall, 4),
            "peak_rss_mb": _peak_rss_mb(),
            "per_source": per_src_al,
        }
        del align_model
        write_json(doc, cpath)
        return doc

    if step == "vad":
        vad_doc = _run_vad_if_needed()
        return {"step": "vad", "status": "COMPLETE", "vad_wall_sec": vad_doc["vad_wall_sec"]}

    if step == "small":
        _run_vad_if_needed()
        sm_asr = _run_asr_pass("small", None, "full")
        sm_al = _run_align_pass("small", sm_asr, "full")
        return {"step": "small", "status": "COMPLETE", "asr_wall_sec": sm_asr["wall_sec"], "align_wall_sec": sm_al["align_wall_sec"]}

    if step == "medium_full":
        _run_vad_if_needed()
        md_asr = _run_asr_pass("medium", None, "full")
        return {"step": "medium_full", "status": "COMPLETE", "asr_wall_sec": md_asr["wall_sec"]}

    if step == "medium_vad_align":
        vad_doc = _run_vad_if_needed()
        md_vad = _run_asr_pass("medium", vad_doc["vad_by_source"], "vad")
        md_full = _read_cache(cache_dir / "asr_medium_full.json")
        if md_full is None:
            raise FileNotFoundError("Missing _cache/asr_medium_full.json; run --step medium_full first.")
        md_al = _run_align_pass("medium", md_full, "full")
        md_vad_al = _run_align_pass("medium", md_vad, "vad")
        return {
            "step": "medium_vad_align",
            "status": "COMPLETE",
            "medium_vad_wall_sec": md_vad["wall_sec"],
            "medium_full_align_sec": md_al["align_wall_sec"],
            "medium_vad_align_sec": md_vad_al["align_wall_sec"],
        }

    if step == "all":
        vad_doc = _run_vad_if_needed()
        sm_asr = _run_asr_pass("small", None, "full")
        _run_align_pass("small", sm_asr, "full")
        md_asr = _run_asr_pass("medium", None, "full")
        md_vad = _run_asr_pass("medium", vad_doc["vad_by_source"], "vad")
        _run_align_pass("medium", md_asr, "full")
        _run_align_pass("medium", md_vad, "vad")
    elif step != "export":
        raise ValueError(f"Unsupported Phase 2 step: {step}")

    # --- Assemble & export from cached real outputs ---
    vad_doc = _read_cache(cache_dir / "vad.json")
    sm_asr = _read_cache(cache_dir / "asr_small_full.json")
    sm_al = _read_cache(cache_dir / "align_small_full.json")
    md_full = _read_cache(cache_dir / "asr_medium_full.json")
    md_vad = _read_cache(cache_dir / "asr_medium_vad.json")
    md_al = _read_cache(cache_dir / "align_medium_full.json")
    md_vad_al = _read_cache(cache_dir / "align_medium_vad.json")
    if not all([vad_doc, sm_asr, sm_al, md_full, md_vad, md_al]):
        raise FileNotFoundError("Missing cached Phase 2 step outputs under _cache/; run all steps first.")

    vad_by_source = vad_doc["vad_by_source"]
    runs_summary: list[dict[str, Any]] = []

    def _summarize_raw(asr_doc: dict[str, Any], vad_mode: str) -> dict[str, Any]:
        all_w = [w for s in sources for w in asr_doc["per_source"][s["source_id"]]["words"]]
        return {
            "run_id": f"faster_whisper_{asr_doc['model_id']}_int8_{vad_mode}_no_align",
            "model_id": asr_doc["model_id"],
            "forced_alignment": False,
            "vad_mode": vad_mode,
            "model_load_sec": asr_doc["model_load_sec"],
            "wall_sec": asr_doc["wall_sec"],
            "rtf": asr_doc["rtf"],
            "peak_rss_mb": asr_doc["peak_rss_mb"],
            "word_count": len(all_w),
            "aligned_count": 0,
            "estimated_count": len(all_w),
            "not_assessed_count": 0,
            "delta_vs_raw_asr": None,
            "wer_vs_human": "NOT_ASSESSED",
            "cer_vs_human": "NOT_ASSESSED",
            "boundary_error_vs_human_ms": "NOT_ASSESSED",
        }

    def _summarize_aligned(asr_doc: dict[str, Any], al_doc: dict[str, Any], vad_mode: str) -> dict[str, Any]:
        if not al_doc["loaded"]:
            return {
                "run_id": f"faster_whisper_{asr_doc['model_id']}_int8_{vad_mode}_plus_whisperx_fa",
                "model_id": asr_doc["model_id"],
                "forced_alignment": True,
                "vad_mode": vad_mode,
                "status": "NOT_ASSESSED",
                "reason": al_doc["load_error"],
                "wall_sec": None,
                "rtf": None,
                "peak_rss_mb": al_doc["peak_rss_mb"],
                "word_count": 0,
                "aligned_count": 0,
                "estimated_count": 0,
                "not_assessed_count": 0,
                "delta_vs_raw_asr": None,
            }
        all_w = [w for s in sources for w in al_doc["per_source"][s["source_id"]]["words"]]
        c_al = sum(al_doc["per_source"][s["source_id"]]["aligned_word_count"] for s in sources)
        c_est = sum(al_doc["per_source"][s["source_id"]]["estimated_word_count"] for s in sources)
        c_na = sum(al_doc["per_source"][s["source_id"]]["not_assessed_word_count"] for s in sources)
        comb_wall = round(float(asr_doc["wall_sec"]) + float(al_doc["align_wall_sec"]), 4)
        return {
            "run_id": f"faster_whisper_{asr_doc['model_id']}_int8_{vad_mode}_plus_whisperx_fa",
            "model_id": asr_doc["model_id"],
            "forced_alignment": True,
            "alignment_model": al_doc["alignment_model_name"],
            "vad_mode": vad_mode,
            "align_wall_sec": al_doc["align_wall_sec"],
            "wall_sec": comb_wall,
            "rtf": round(comb_wall / total_audio_dur, 4) if total_audio_dur > 0 else None,
            "peak_rss_mb": max(float(asr_doc["peak_rss_mb"]), float(al_doc["peak_rss_mb"])),
            "word_count": len(all_w),
            "aligned_count": c_al,
            "estimated_count": c_est,
            "not_assessed_count": c_na,
            "delta_vs_raw_asr": _aggregate_delta_stats(all_w),
            "wer_vs_human": "NOT_ASSESSED",
            "cer_vs_human": "NOT_ASSESSED",
            "boundary_error_vs_human_ms": "NOT_ASSESSED",
        }

    runs_summary.extend(
        [
            _summarize_raw(sm_asr, "full_clip"),
            _summarize_aligned(sm_asr, sm_al, "full_clip"),
            _summarize_raw(md_full, "full_clip"),
            _summarize_aligned(md_full, md_al, "full_clip"),
            _summarize_raw(md_vad, "vad_padded"),
        ]
    )
    if md_vad_al is not None:
        runs_summary.append(_summarize_aligned(md_vad, md_vad_al, "vad_padded"))

    small_vs_medium_diff = []
    full_vs_vad_diff = []
    for s in sources:
        sid = s["source_id"]
        d_sm = count_token_differences(
            [w["text_raw"] for w in sm_asr["per_source"][sid]["words"]],
            [w["text_raw"] for w in md_full["per_source"][sid]["words"]],
        )
        small_vs_medium_diff.append({"source_id": sid, **d_sm})
        d_fv = count_token_differences(
            [w["text_raw"] for w in md_full["per_source"][sid]["words"]],
            [w["text_raw"] for w in md_vad["per_source"][sid]["words"]],
        )
        full_vs_vad_diff.append(
            {
                "source_id": sid,
                "full_word_count": d_fv["count_a"],
                "vad_word_count": d_fv["count_b"],
                "delta_vad_minus_full": d_fv["token_delta_b_minus_a"],
                "edit_distance": d_fv["edit_distance"],
                "full_wall_sec": md_full["per_source"][sid]["wall_sec"],
                "vad_wall_sec": md_vad["per_source"][sid]["wall_sec"],
            }
        )

    sel_model = str(asr_cfg["default_export_model"])
    sel_mode = str(asr_cfg.get("default_export_vad_mode", "full_clip"))
    if sel_model == "medium" and sel_mode == "vad_padded" and md_vad_al is not None:
        active_asr_doc, active_al_doc = md_vad, md_vad_al
    elif sel_model == "medium":
        active_asr_doc, active_al_doc = md_full, md_al
    else:
        active_asr_doc, active_al_doc = sm_asr, sm_al

    frame_maps = {
        s["source_id"]: load_source_frame_map(
            s["source_id"],
            Path(s["frame_map_path"]),
            fps_rational_str=s["probe"]["video"].get("avg_frame_rate"),
        )
        for s in sources
    }

    final_words: list[dict[str, Any]] = []
    final_segments: list[dict[str, Any]] = []
    final_events: list[dict[str, Any]] = []
    final_speakers: list[dict[str, Any]] = []

    for s in sources:
        sid = s["source_id"]
        fmap = frame_maps[sid]
        asr_res = active_asr_doc["per_source"][sid]
        al_res = active_al_doc["per_source"].get(sid) if active_al_doc["loaded"] else None
        src_words_raw = al_res["words"] if al_res is not None else asr_res["words"]

        src_words_mapped: list[dict[str, Any]] = []
        for idx, w in enumerate(src_words_raw, start=1):
            ws = float(w["start_sec"]) if w.get("start_sec") is not None else 0.0
            we = float(w["end_sec"]) if w.get("end_sec") is not None else ws
            tb = fmap.span_to_timebase(ws, we)
            flags = classify_word_flags(w["text_raw"])
            rec = {
                "word_id": f"{sid}_W{idx:04d}",
                "source_id": sid,
                "segment_index": w["segment_index"],
                **tb,
                "text_raw": w["text_raw"],
                "text_display": normalize_persian_display(w["text_raw"], use_persian_digits=True),
                "event_type": "spoken_word",
                "source_origin": w["timing_source"],
                "confidence": w.get("probability"),
                "alignment_score": w.get("alignment_score"),
                "alignment_status": w["alignment_status"],
                "alignment_issue": w.get("alignment_issue"),
                "raw_asr_start_sec": w.get("raw_asr_start_sec", w.get("start_sec")),
                "raw_asr_end_sec": w.get("raw_asr_end_sec", w.get("end_sec")),
                "start_delta_vs_asr_ms": w.get("start_delta_vs_asr_ms"),
                "end_delta_vs_asr_ms": w.get("end_delta_vs_asr_ms"),
                "lexical_flags": flags,
                "speaker_label": "UNKNOWN",
                "evidence_id": None,
                "review_status": "PENDING_REVIEW" if (
                    flags
                    or w["alignment_status"] != "ALIGNED"
                    or (w.get("probability") is not None and float(w["probability"]) < float(cfg["events"]["low_confidence_threshold"]))
                ) else "UNREVIEWED_MACHINE",
            }
            src_words_mapped.append(rec)
            final_words.append(rec)

        for seg in asr_res["segments"]:
            seg_words = [w for w in src_words_mapped if w["segment_index"] == seg["segment_index"]]
            seg_s = min((w["start_sec"] for w in seg_words), default=float(seg["start_sec"]))
            seg_e = max((w["end_sec"] for w in seg_words), default=float(seg["end_sec"]))
            tb = fmap.span_to_timebase(seg_s, seg_e)
            final_segments.append(
                {
                    "segment_id": f"{sid}_SEG{seg['segment_index'] + 1:03d}",
                    "source_id": sid,
                    **tb,
                    "text_raw": seg["text_raw"],
                    "text_display": normalize_persian_display(seg["text_raw"], use_persian_digits=True),
                    "event_type": "speech_segment",
                    "source_origin": f"faster_whisper_{sel_model}_int8_{sel_mode}" + ("+whisperx_fa" if al_res else ""),
                    "speaker_label": "UNKNOWN",
                    "confidence": round(float(np.exp(seg["avg_logprob"])), 4),
                    "avg_logprob": seg["avg_logprob"],
                    "no_speech_prob": seg["no_speech_prob"],
                    "compression_ratio": seg["compression_ratio"],
                    "word_count": len(seg_words),
                    "evidence_id": None,
                    "review_status": "PENDING_REVIEW",
                }
            )

        ev_list, spk_list = detect_speech_events(
            source_id=sid,
            wav_path=Path(s["audio_16k"]["path"]),
            fmap=fmap,
            vad_info=vad_by_source[sid],
            words=src_words_mapped,
            cfg_events=cfg["events"],
        )
        final_events.extend(ev_list)
        final_speakers.extend(spk_list)

    evidence_index = _attach_evidence(
        sources_by_id=sources_by_id,
        events=final_events,
        segments=final_segments,
        out_dir=out_dir,
        max_per_source=int(cfg["events"].get("max_evidence_items_per_source", 8)),
        pad_ms=float(cfg["events"].get("evidence_pad_ms", 250.0)),
    )

    seg_ev_map = {s["segment_id"]: s["evidence_id"] for s in final_segments if s.get("evidence_id")}
    for w in final_words:
        sid_key = f"{w['source_id']}_SEG{w['segment_index'] + 1:03d}"
        if sid_key in seg_ev_map:
            w["evidence_id"] = seg_ev_map[sid_key]

    source_integrity = {s["source_id"]: sha256_file(Path(s["path"])) == s["sha256"] for s in sources}

    benchmark_doc: dict[str, Any] = {
        "schema_version": "1.0.0",
        "phase2_version": PHASE2_VERSION,
        "generated_at_utc": now_utc,
        "host_profile": host_profile,
        "policy": {
            "cpu_only": True,
            "pyannote_used": False,
            "gated_models_used": False,
            "gemini_used_as_reference": False,
            "paid_apis_used": False,
            "source_integrity_all_unchanged": all(source_integrity.values()),
        },
        "total_audio_duration_sec": total_audio_dur,
        "vad_wall_sec": vad_doc["vad_wall_sec"],
        "alignment_model": {
            "model_name": align_cfg["model_name"],
            "language_code": align_cfg["language_code"],
            "loaded": bool(active_al_doc["loaded"]),
            "load_sec": active_al_doc["load_sec"],
            "load_error": active_al_doc["load_error"],
        },
        "selected_export_model": f"{sel_model} ({sel_mode})",
        "runs": runs_summary,
        "small_vs_medium_diff": small_vs_medium_diff,
        "full_vs_vad_diff": full_vs_vad_diff,
        "vad_by_source": vad_by_source,
        "human_reference_metrics": {
            "status": "NOT_ASSESSED",
            "reason": "Independent human-annotated ground truth is not yet populated in ground_truth_review.csv.",
            "target_median_word_err_ms": cfg["events"]["target_median_word_err_ms"],
            "target_p95_word_err_ms": cfg["events"]["target_p95_word_err_ms"],
            "wer_fa": "NOT_ASSESSED",
            "cer_fa": "NOT_ASSESSED",
            "median_word_boundary_error_ms": "NOT_ASSESSED",
            "p95_word_boundary_error_ms": "NOT_ASSESSED",
            "pause_detection_precision_recall": "NOT_ASSESSED",
            "large_v3_status": "NOT_ASSESSED",
        },
        "source_integrity_after_phase2": source_integrity,
        "evidence_count": len(evidence_index),
    }

    write_json(final_words, out_dir / "words.json")
    write_json(final_segments, out_dir / "speech_segments.json")
    write_json(final_events, out_dir / "speech_events.json")
    write_json(final_speakers, out_dir / "speaker_candidates.json")
    write_json(evidence_index, out_dir / "evidence" / "evidence_index.json")
    write_json(benchmark_doc, out_dir / "alignment_benchmark.json")

    write_transcript_txt(final_segments, out_dir / "transcript.raw.fa.txt", "text_raw")
    write_transcript_txt(final_segments, out_dir / "transcript.display.fa.txt", "text_display")
    (out_dir / "transcript.srt").write_text(build_srt(final_segments, use_display=False), encoding="utf-8")
    (out_dir / "transcript.display.srt").write_text(build_srt(final_segments, use_display=True), encoding="utf-8")
    write_ground_truth_review_csv(final_segments, final_events, out_dir / "ground_truth_review.csv")

    report_md = render_phase2_report_fa(
        benchmark=benchmark_doc,
        words=final_words,
        segments=final_segments,
        events=final_events,
        speaker_candidates=final_speakers,
    )
    (out_dir / "phase2_report.fa.md").write_text(report_md, encoding="utf-8")

    write_json(
        {
            "small_full": sm_asr["per_source"],
            "medium_full": md_full["per_source"],
            "medium_vad_padded": md_vad["per_source"],
        },
        out_dir / "asr_model_hypotheses.json",
    )

    if schemas_dir is not None:
        if (schemas_dir / "phase2_word.schema.json").exists():
            for w in final_words:
                assert_valid_document(w, schemas_dir / "phase2_word.schema.json")
        if (schemas_dir / "phase2_event.schema.json").exists():
            for ev in final_events:
                assert_valid_document(ev, schemas_dir / "phase2_event.schema.json")

    return benchmark_doc
