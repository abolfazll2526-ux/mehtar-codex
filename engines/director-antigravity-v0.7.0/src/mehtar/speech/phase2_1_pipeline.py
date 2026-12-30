"""Phase 2.1 Persian Speech Accuracy Hardening pipeline (v0.2.1).

Preserves Phase 2 v0.2.0 outputs untouched under `workspace/phase2/` and writes all
new outputs under `workspace/phase2_1/`.
"""

from __future__ import annotations

import csv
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
from .align import load_persian_align_model
from .asr import load_faster_whisper_model, transcribe_file_faster_whisper
from .compare import compare_three_models_for_source
from .evaluator import evaluate_against_human_csv
from .evidence import extract_frame_png, extract_wav_snippet
from .export import write_json
from .frame_mapper import load_source_frame_map
from .glossary import apply_glossary_to_segments
from .local_align import align_segments_locally
from .persian_text import count_token_differences, normalize_for_metric, normalize_persian_display
from .vad import acoustic_band_features, load_pcm16_mono
from .workbench import build_review_workbench_html

PHASE2_1_VERSION = "0.2.1"


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)


def _read_cache(path: Path) -> Any | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _run_large_for_sources(
    source_ids: list[str],
    sources_by_id: dict[str, dict[str, Any]],
    vad_by_source: dict[str, Any],
    cfg: dict[str, Any],
    cache_dir: Path,
) -> dict[str, Any]:
    lcfg = cfg["asr_large"]
    cpu_threads = int(cfg.get("cpu_threads", 4))
    results: dict[str, Any] = {}
    need = [sid for sid in source_ids if not (cache_dir / f"large_v3_{sid}.json").exists()]
    if need:
        print(f"[phase2.1] Loading faster-whisper '{lcfg['model_id']}' INT8 for {need}...", file=sys.stderr, flush=True)
        t_ld = time.perf_counter()
        fw_model = load_faster_whisper_model(lcfg["model_id"], cpu_threads=cpu_threads)
        load_sec = round(time.perf_counter() - t_ld, 4)
        print(f"[phase2.1] Loaded large-v3 in {load_sec}s (rss={read_proc_rss_mb()}MB, peak={_peak_rss_mb()}MB)", file=sys.stderr, flush=True)

        for sid in need:
            s = sources_by_id[sid]
            vad_chunks = [
                (seg["start_sec"], seg["end_sec"])
                for seg in vad_by_source[sid]["padded_segments"]
            ] or None
            res = transcribe_file_faster_whisper(
                model=fw_model,
                model_id="large-v3",
                wav_path=Path(s["audio_16k"]["path"]),
                language=str(lcfg["language"]),
                beam_size=int(lcfg["beam_size"]),
                best_of=int(lcfg["best_of"]),
                temperature=lcfg["temperature"],
                compression_ratio_threshold=float(lcfg["compression_ratio_threshold"]),
                log_prob_threshold=float(lcfg["log_prob_threshold"]),
                no_speech_threshold=float(lcfg["no_speech_threshold"]),
                repetition_penalty=float(lcfg["repetition_penalty"]),
                condition_on_previous_text=bool(lcfg["condition_on_previous_text"]),
                vad_segments=vad_chunks,
            )
            doc = {
                "source_id": sid,
                "model_load_sec": load_sec,
                "peak_rss_mb": _peak_rss_mb(),
                "current_rss_mb": read_proc_rss_mb(),
                "result": res,
            }
            write_json(doc, cache_dir / f"large_v3_{sid}.json")
            print(
                f"[phase2.1]   large-v3 vad {sid}: {len(res['words'])}w in {res['wall_sec']}s (rtf={res['rtf']}, peak_rss={doc['peak_rss_mb']}MB)",
                file=sys.stderr,
                flush=True,
            )
        del fw_model

    for sid in source_ids:
        results[sid] = _read_cache(cache_dir / f"large_v3_{sid}.json")
    return results


def _detect_suspicious_tokens(
    sources: list[dict[str, Any]],
    med_vad_by_src: dict[str, Any],
    med_full_by_src: dict[str, Any],
    large_by_src: dict[str, Any],
    frame_maps: dict[str, Any],
    audio_dir: Path,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    tail_win = float(cfg["suspicious_tokens"]["tail_window_sec"])
    low_conf = float(cfg["suspicious_tokens"]["low_conf_threshold"])
    out: list[dict[str, Any]] = []
    idx = 0
    for s in sources:
        sid = s["source_id"]
        dur = float(s["audio_16k"]["duration_sec"])
        wav_path = Path(s["audio_16k"]["path"])
        fmap = frame_maps[sid]
        full_tokens = {normalize_for_metric(w["text_raw"]) for w in med_full_by_src[sid]["words"]}
        lg_doc = large_by_src.get(sid)
        lg_tokens = {normalize_for_metric(w["text_raw"]) for w in lg_doc["result"]["words"]} if lg_doc else set()

        for w in med_vad_by_src[sid]["words"]:
            tok = normalize_for_metric(w["text_raw"])
            ws, we = float(w["start_sec"]), float(w["end_sec"])
            prob = w.get("probability")
            reasons: list[str] = []
            if we >= dur - tail_win and tok not in full_tokens:
                reasons.append("padding_tail_only_absent_in_medium_full")
            if we >= dur - tail_win and lg_doc and tok not in lg_tokens:
                reasons.append("padding_tail_absent_in_large_v3")
            if prob is not None and float(prob) < low_conf and we >= dur - 1.0:
                reasons.append(f"low_conf_near_end:{prob}")
            if not reasons:
                continue
            idx += 1
            sid_ev = f"SUSP_{sid}_{idx:03d}"
            tb = fmap.span_to_timebase(ws, we)
            wav_meta = extract_wav_snippet(wav_path, audio_dir / f"{sid_ev}.wav", ws, we, pad_ms=600.0)
            out.append(
                {
                    "flag_id": sid_ev,
                    "source_id": sid,
                    **tb,
                    "text_raw": w["text_raw"],
                    "confidence": prob,
                    "present_in_medium_full": tok in full_tokens,
                    "present_in_large_v3": (tok in lg_tokens) if lg_doc else None,
                    "reason": "; ".join(reasons),
                    "evidence_audio_path": wav_meta["audio_evidence_path"],
                    "decision": "KEEP_FLAGGED_DO_NOT_DELETE",
                    "review_status": "PENDING_REVIEW",
                }
            )
    return out


def _audit_countdowns(
    sources_by_id: dict[str, dict[str, Any]],
    med_vad_words_by_src: dict[str, list[dict[str, Any]]],
    small_by_src: dict[str, Any],
    large_by_src: dict[str, Any],
    frame_maps: dict[str, Any],
    out_dir: Path,
    pad_before_ms: float = 1000.0,
    pad_after_ms: float = 1000.0,
) -> list[dict[str, Any]]:
    """Deep-audit C1532 ('3 2 1' cue) and C1534 ('یک' cue) with >=1s audio margin."""
    cd_audio = out_dir / "evidence" / "countdowns"
    cd_frames = out_dir / "evidence" / "countdowns"
    audits: list[dict[str, Any]] = []

    specs = [
        ("C1532", ["3", "2", "1", "۳", "۲", "۱", "یه", "بار", "دیگه", "بگی"], 18.0, 20.4),
        ("C1534", ["یک", "۱", "1"], 0.0, 1.0),
    ]
    for idx, (sid, tokens, win_lo, win_hi) in enumerate(specs, start=1):
        s = sources_by_id[sid]
        wav_path = Path(s["audio_16k"]["path"])
        vid_path = Path(s["path"])
        fmap = frame_maps[sid]
        samples, sr = load_pcm16_mono(wav_path)

        matched_med = [
            w for w in med_vad_words_by_src[sid]
            if win_lo <= float(w["start_sec"]) <= win_hi and normalize_for_metric(w["text_raw"]) in {normalize_for_metric(t) for t in tokens}
        ]
        if not matched_med:
            continue
        t_s = min(float(w["start_sec"]) for w in matched_med)
        t_e = max(float(w["end_sec"]) for w in matched_med)
        cue_text_med = " ".join(w["text_raw"] for w in matched_med)
        confs = [float(w["confidence"]) for w in matched_med if w.get("confidence") is not None]
        avg_conf = round(sum(confs) / len(confs), 4) if confs else None

        # Check overlap with words outside this cue span.
        outside_overlap = [
            w["text_raw"]
            for w in med_vad_words_by_src[sid]
            if w not in matched_med
            and float(w["start_sec"]) < t_e + 0.04
            and float(w["end_sec"]) > t_s - 0.04
        ]

        # Check Small and Large-v3 in expanded window [t_s-0.5, t_e+0.5].
        sm_words = [w["text_raw"] for w in small_by_src[sid]["words"] if t_s - 0.5 <= float(w["start_sec"]) <= t_e + 0.5]
        lg_doc = large_by_src.get(sid)
        lg_words = (
            [w["text_raw"] for w in lg_doc["result"]["words"] if t_s - 0.5 <= float(w["start_sec"]) <= t_e + 0.5]
            if lg_doc
            else None
        )

        # Slice audio with >= 1.0s before and after.
        pad_max = max(pad_before_ms, pad_after_ms)
        wav_meta = extract_wav_snippet(wav_path, cd_audio / f"CD_{sid}_{idx:02d}.wav", t_s, t_e, pad_ms=pad_max)
        s_samp = samples[int(round(t_s * sr)) : int(round(t_e * sr))]
        feats = acoustic_band_features(s_samp, sr)
        tb = fmap.span_to_timebase(t_s, t_e)
        mid_frame = (tb["start_frame"] + tb["end_frame_exclusive"] - 1) // 2
        png_start = extract_frame_png(vid_path, cd_frames / f"CD_{sid}_start_f{tb['start_frame']:04d}.png", tb["start_frame"])
        png_mid = extract_frame_png(vid_path, cd_frames / f"CD_{sid}_mid_f{mid_frame:04d}.png", mid_frame)
        png_end = extract_frame_png(vid_path, cd_frames / f"CD_{sid}_end_f{tb['end_frame_exclusive']-1:04d}.png", tb["end_frame_exclusive"] - 1)

        audits.append(
            {
                "audit_id": f"CD_{sid}_{idx:02d}",
                "source_id": sid,
                "target_start_sec": tb["start_sec"],
                "target_end_sec": tb["end_sec"],
                "start_pts": tb["start_pts"],
                "end_pts": tb["end_pts"],
                "start_frame": tb["start_frame"],
                "end_frame_exclusive": tb["end_frame_exclusive"],
                "time_base": tb["time_base"],
                "fps_rational": tb["fps_rational"],
                "cue_text_medium": cue_text_med,
                "medium_mean_confidence": avg_conf,
                "small_match": " ".join(sm_words) if sm_words else "(عدم تشخیص در Small)",
                "large_match": (" ".join(lg_words) if lg_words else "(عدم تشخیص در Large-v3)") if lg_words is not None else "NOT_RUN",
                "overlap_with_other_speech": bool(outside_overlap),
                "overlapping_words": outside_overlap,
                "rms_dbfs": feats["rms_dbfs"],
                "spectral_centroid_hz": feats["spectral_centroid_hz"],
                "pad_before_requested_ms": pad_before_ms,
                "pad_after_requested_ms": pad_after_ms,
                "evidence_audio_path": wav_meta["audio_evidence_path"],
                "snippet_start_sec": wav_meta["snippet_start_sec"],
                "snippet_end_sec": wav_meta["snippet_end_sec"],
                "frame_pngs": [png_start, png_mid, png_end],
                "speaker_label": "UNKNOWN",
                "review_status": "PENDING_REVIEW",
                "note": "Speaker identity remains UNKNOWN until verified by human review or consented diarization.",
            }
        )
    return audits


def run_phase2_1_pipeline(
    manifest_path: Path,
    phase2_cache_dir: Path,
    config_path: Path,
    glossary_path: Path,
    out_dir: Path,
    step: str = "build",
) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if cfg.get("allow_pyannote") or cfg.get("allow_gated_models") or cfg.get("allow_gemini_as_reference"):
        raise ValueError("Phase 2.1 policy forbids Pyannote, gated models, or Gemini reference.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = manifest["sources"]
    sources_by_id = {s["source_id"]: s for s in sources}
    for s in sources:
        if sha256_file(Path(s["path"])) != s["sha256"]:
            raise RuntimeError(f"Source file hash drift detected for {s['source_id']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    vad_doc = _read_cache(phase2_cache_dir / "vad.json")
    sm_doc = _read_cache(phase2_cache_dir / "asr_small_full.json")
    md_vad_doc = _read_cache(phase2_cache_dir / "asr_medium_vad.json")
    md_full_doc = _read_cache(phase2_cache_dir / "asr_medium_full.json")
    if not all([vad_doc, sm_doc, md_vad_doc, md_full_doc]):
        raise FileNotFoundError("Missing Phase 2 v0.2.0 cache JSONs under workspace/phase2/_cache/")

    vad_by_source = vad_doc["vad_by_source"]

    if step == "large_pilot":
        pilot = list(cfg["pilot_sources"])
        res = _run_large_for_sources(pilot, sources_by_id, vad_by_source, cfg, cache_dir)
        max_rss = max(float(v["peak_rss_mb"]) for v in res.values())
        viable = max_rss <= float(cfg["asr_large"]["max_acceptable_rss_mb"])
        return {
            "step": "large_pilot",
            "status": "COMPLETE",
            "pilot_sources": pilot,
            "max_peak_rss_mb": max_rss,
            "viable_for_all_four": viable,
            "per_source": {
                sid: {"words": len(v["result"]["words"]), "wall_sec": v["result"]["wall_sec"], "rtf": v["result"]["rtf"], "peak_rss_mb": v["peak_rss_mb"], "text_raw": v["result"]["text_raw"]}
                for sid, v in res.items()
            },
        }

    if step == "large_rest":
        rest = [sid for sid in cfg["all_sources"] if sid not in cfg["pilot_sources"]]
        res = _run_large_for_sources(rest, sources_by_id, vad_by_source, cfg, cache_dir)
        return {
            "step": "large_rest",
            "status": "COMPLETE",
            "sources": rest,
            "per_source": {
                sid: {"words": len(v["result"]["words"]), "wall_sec": v["result"]["wall_sec"], "rtf": v["result"]["rtf"], "peak_rss_mb": v["peak_rss_mb"], "text_raw": v["result"]["text_raw"]}
                for sid, v in res.items()
            },
        }

    if step != "build":
        raise ValueError(f"Unsupported Phase 2.1 step: {step}")

    # Load all cached Large-v3 results available.
    large_by_src: dict[str, Any] = {}
    for sid in cfg["all_sources"]:
        doc = _read_cache(cache_dir / f"large_v3_{sid}.json")
        if doc is not None:
            large_by_src[sid] = doc

    frame_maps = {
        s["source_id"]: load_source_frame_map(
            s["source_id"], Path(s["frame_map_path"]), s["probe"]["video"].get("avg_frame_rate")
        )
        for s in sources
    }

    # --- Locally constrained forced alignment on Small, Medium(vad), and Large-v3 ---
    import torch
    torch.set_num_threads(int(cfg.get("cpu_threads", 4)))
    al_cfg = cfg["alignment"]
    align_model, align_meta = load_persian_align_model(
        model_name=al_cfg["model_name"], language_code=al_cfg["language_code"], device="cpu"
    )
    pad_ms = float(al_cfg["local_chunk_pad_ms"])
    max_shift_ms = float(al_cfg["max_align_shift_ms"])
    min_dur_ms = float(al_cfg["min_segment_dur_ms"])

    local_al_stats: dict[str, Any] = {"small_full": {}, "medium_vad": {}, "large_v3_vad": {}}
    local_words_small: dict[str, list[dict[str, Any]]] = {}
    local_words_med: dict[str, list[dict[str, Any]]] = {}
    local_words_large: dict[str, list[dict[str, Any]]] = {}

    for s in sources:
        sid = s["source_id"]
        wav_path = Path(s["audio_16k"]["path"])
        fmap = frame_maps[sid]

        sm_al = align_segments_locally(
            sm_doc["per_source"][sid], wav_path, align_model, align_meta,
            local_chunk_pad_ms=pad_ms, max_align_shift_ms=max_shift_ms, min_segment_dur_ms=min_dur_ms,
        )
        md_al = align_segments_locally(
            md_vad_doc["per_source"][sid], wav_path, align_model, align_meta,
            local_chunk_pad_ms=pad_ms, max_align_shift_ms=max_shift_ms, min_segment_dur_ms=min_dur_ms,
        )
        local_al_stats["small_full"][sid] = {k: v for k, v in sm_al.items() if k != "words"}
        local_al_stats["medium_vad"][sid] = {k: v for k, v in md_al.items() if k != "words"}
        local_words_small[sid] = sm_al["words"]
        local_words_med[sid] = [
            {
                **w,
                **fmap.span_to_timebase(float(w["start_sec"]), float(w["end_sec"])),
                "confidence": w.get("probability"),
                "speaker_label": "UNKNOWN",
            }
            for w in md_al["words"]
        ]
        if sid in large_by_src:
            lg_al = align_segments_locally(
                large_by_src[sid]["result"], wav_path, align_model, align_meta,
                local_chunk_pad_ms=pad_ms, max_align_shift_ms=max_shift_ms, min_segment_dur_ms=min_dur_ms,
            )
            local_al_stats["large_v3_vad"][sid] = {k: v for k, v in lg_al.items() if k != "words"}
            local_words_large[sid] = lg_al["words"]

    del align_model

    # --- 3-way raw disagreement comparison ---
    disagreements: list[dict[str, Any]] = []
    diff_audio_dir = out_dir / "evidence" / "disagreements"
    for s in sources:
        sid = s["source_id"]
        disagreements.extend(
            compare_three_models_for_source(
                source_id=sid,
                small_words=local_words_small[sid],
                medium_words=local_words_med[sid],
                large_words=local_words_large.get(sid),
                fmap=frame_maps[sid],
                wav_path=Path(s["audio_16k"]["path"]),
                audio_out_dir=diff_audio_dir,
            )
        )

    # --- Build hardened segments + proposal-only glossary ---
    seg_audio_dir = out_dir / "evidence" / "segments"
    raw_segments: list[dict[str, Any]] = []
    for s in sources:
        sid = s["source_id"]
        fmap = frame_maps[sid]
        wav_path = Path(s["audio_16k"]["path"])
        for seg in md_vad_doc["per_source"][sid]["segments"]:
            seg_words = [w for w in local_words_med[sid] if int(w["segment_index"]) == int(seg["segment_index"])]
            seg_s = min((float(w["start_sec"]) for w in seg_words), default=float(seg["start_sec"]))
            seg_e = max((float(w["end_sec"]) for w in seg_words), default=float(seg["end_sec"]))
            tb = fmap.span_to_timebase(seg_s, seg_e)
            seg_id = f"{sid}_SEG{int(seg['segment_index'])+1:03d}"
            wav_meta = extract_wav_snippet(wav_path, seg_audio_dir / f"{seg_id}.wav", seg_s, seg_e, pad_ms=250.0)
            raw_segments.append(
                {
                    "segment_id": seg_id,
                    "source_id": sid,
                    **tb,
                    "text_raw": seg["text_raw"],
                    "text_display": normalize_persian_display(seg["text_raw"], use_persian_digits=True),
                    "event_type": "speech_segment",
                    "source_origin": "faster_whisper_medium_int8_vad_padded+whisperx_local_fa",
                    "speaker_label": "UNKNOWN",
                    "confidence": round(float(np.exp(seg["avg_logprob"])), 4),
                    "local_audio_url": wav_meta["audio_evidence_path"],
                    "review_status": "PENDING_REVIEW",
                }
            )

    segments_with_glossary, glossary_proposals = apply_glossary_to_segments(raw_segments, glossary_path)

    # --- Suspicious padding-edge tokens (e.g., 'شاید' at end of C1534) ---
    suspicious_tokens = _detect_suspicious_tokens(
        sources=sources,
        med_vad_by_src=md_vad_doc["per_source"],
        med_full_by_src=md_full_doc["per_source"],
        large_by_src=large_by_src,
        frame_maps=frame_maps,
        audio_dir=out_dir / "evidence" / "suspicious",
        cfg=cfg,
    )

    # --- Deep countdown audits (>=1.0s margin) ---
    countdown_audits = _audit_countdowns(
        sources_by_id=sources_by_id,
        med_vad_words_by_src=local_words_med,
        small_by_src=sm_doc["per_source"],
        large_by_src=large_by_src,
        frame_maps=frame_maps,
        out_dir=out_dir,
        pad_before_ms=float(cfg["countdown_audit"]["pad_before_ms"]),
        pad_after_ms=float(cfg["countdown_audit"]["pad_after_ms"]),
    )

    # --- Pairwise token diff summaries (Large vs Medium, Large vs Small, Medium vs Small) ---
    total_dur = round(sum(float(s["audio_16k"]["duration_sec"]) for s in sources), 4)
    pairwise_diffs: list[dict[str, Any]] = []
    large_total_wall = 0.0
    large_max_rss = 0.0
    for s in sources:
        sid = s["source_id"]
        sm_toks = [w["text_raw"] for w in sm_doc["per_source"][sid]["words"]]
        md_toks = [w["text_raw"] for w in md_vad_doc["per_source"][sid]["words"]]
        lg_doc = large_by_src.get(sid)
        row: dict[str, Any] = {
            "source_id": sid,
            "duration_sec": float(s["audio_16k"]["duration_sec"]),
            "small_words": len(sm_toks),
            "medium_vad_words": len(md_toks),
            "medium_vs_small": count_token_differences(sm_toks, md_toks),
            "large_v3_ran": lg_doc is not None,
        }
        if lg_doc is not None:
            lg_toks = [w["text_raw"] for w in lg_doc["result"]["words"]]
            large_total_wall += float(lg_doc["result"]["wall_sec"])
            large_max_rss = max(large_max_rss, float(lg_doc["peak_rss_mb"]))
            row.update(
                {
                    "large_v3_words": len(lg_toks),
                    "large_v3_wall_sec": lg_doc["result"]["wall_sec"],
                    "large_v3_rtf": lg_doc["result"]["rtf"],
                    "large_v3_peak_rss_mb": lg_doc["peak_rss_mb"],
                    "large_v3_text_raw": lg_doc["result"]["text_raw"],
                    "medium_vad_text_raw": md_vad_doc["per_source"][sid]["text_raw"],
                    "small_text_raw": sm_doc["per_source"][sid]["text_raw"],
                    "large_vs_medium": count_token_differences(md_toks, lg_toks),
                    "large_vs_small": count_token_differences(sm_toks, lg_toks),
                }
            )
        pairwise_diffs.append(row)

    # Check source integrity.
    src_integrity = {s["source_id"]: sha256_file(Path(s["path"])) == s["sha256"] for s in sources}

    # Generate blank initial CSV matching workbench export format.
    csv_path = out_dir / "ground_truth_review.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        fields = [
            "review_id", "source_id", "item_type", "start_sec", "end_sec",
            "start_frame", "end_frame_exclusive", "start_pts", "end_pts",
            "asr_text_raw", "asr_text_display", "event_type", "evidence_id",
            "human_text_verified", "human_start_ms_verified", "human_end_ms_verified",
            "human_speaker_label", "human_verdict", "notes",
        ]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for i, seg in enumerate(segments_with_glossary, start=1):
            writer.writerow({
                "review_id": f"SEG_{i:04d}", "source_id": seg["source_id"], "item_type": "speech_segment",
                "start_sec": seg["start_sec"], "end_sec": seg["end_sec"],
                "start_frame": seg["start_frame"], "end_frame_exclusive": seg["end_frame_exclusive"],
                "start_pts": seg["start_pts"], "end_pts": seg["end_pts"],
                "asr_text_raw": seg["text_raw"], "asr_text_display": seg["text_display"],
                "event_type": seg["event_type"], "evidence_id": seg["segment_id"],
                "human_text_verified": "", "human_start_ms_verified": "", "human_end_ms_verified": "",
                "human_speaker_label": "", "human_verdict": "", "notes": "",
            })
        for d in disagreements:
            writer.writerow({
                "review_id": d["disagreement_id"], "source_id": d["source_id"], "item_type": "model_disagreement",
                "start_sec": d["start_sec"], "end_sec": d["end_sec"],
                "start_frame": d["start_frame"], "end_frame_exclusive": d["end_frame_exclusive"],
                "start_pts": d["start_pts"], "end_pts": d["end_pts"],
                "asr_text_raw": d["medium_text"], "asr_text_display": d["large_text"] or "",
                "event_type": d["agreement_pattern"], "evidence_id": d["disagreement_id"],
                "human_text_verified": "", "human_start_ms_verified": "", "human_end_ms_verified": "",
                "human_speaker_label": "", "human_verdict": "", "notes": "",
            })

    human_eval = evaluate_against_human_csv(csv_path)

    model_comparison = {
        "schema_version": "1.0.0",
        "phase2_1_version": PHASE2_1_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "host_profile": collect_host_profile(),
        "policy": {
            "cpu_only": True,
            "pyannote_used": False,
            "gated_models_used": False,
            "gemini_used_as_reference": False,
            "paid_apis_used": False,
            "source_integrity_all_unchanged": all(src_integrity.values()),
        },
        "total_audio_duration_sec": total_dur,
        "models_overview": {
            "small_full": {"wall_sec": sm_doc["wall_sec"], "rtf": sm_doc["rtf"], "peak_rss_mb": sm_doc["peak_rss_mb"]},
            "medium_vad_padded": {"wall_sec": md_vad_doc["wall_sec"], "rtf": md_vad_doc["rtf"], "peak_rss_mb": md_vad_doc["peak_rss_mb"]},
            "large_v3_vad_padded": {
                "ran_sources": sorted(large_by_src.keys()),
                "wall_sec": round(large_total_wall, 4),
                "rtf": round(large_total_wall / total_dur, 4) if total_dur > 0 and len(large_by_src) == len(sources) else None,
                "peak_rss_mb": large_max_rss,
            },
        },
        "pairwise_diffs": pairwise_diffs,
        "local_alignment_stats": local_al_stats,
        "disagreement_count": len(disagreements),
        "glossary_proposal_count": len(glossary_proposals),
        "suspicious_token_count": len(suspicious_tokens),
        "countdown_audit_count": len(countdown_audits),
        "human_reference_evaluation": human_eval,
        "provisional_default_model": "medium (vad_padded) — provisional until human ground truth establishes Large-v3 vs Medium WER/CER superiority",
        "source_integrity_after_phase2_1": src_integrity,
    }

    # Write all Phase 2.1 JSONs + HTML workbench.
    write_json(model_comparison, out_dir / "model_comparison_3way.json")
    write_json(disagreements, out_dir / "disagreements.json")
    write_json(segments_with_glossary, out_dir / "segments_hardened.json")
    write_json([w for sid in cfg["all_sources"] for w in local_words_med[sid]], out_dir / "words_local_aligned.json")
    write_json(glossary_proposals, out_dir / "glossary_corrections_log.json")
    write_json(suspicious_tokens, out_dir / "suspicious_tokens.json")
    write_json(countdown_audits, out_dir / "countdown_audits.json")
    write_json(human_eval, out_dir / "human_evaluation.json")
    write_json(
        {
            sid: {
                "small_raw": sm_doc["per_source"][sid]["text_raw"],
                "medium_vad_raw": md_vad_doc["per_source"][sid]["text_raw"],
                "medium_full_raw": md_full_doc["per_source"][sid]["text_raw"],
                "large_v3_vad_raw": large_by_src[sid]["result"]["text_raw"] if sid in large_by_src else None,
            }
            for sid in cfg["all_sources"]
        },
        out_dir / "raw_3way_transcripts.json",
    )

    build_review_workbench_html(
        sources=sources,
        segments=segments_with_glossary,
        disagreements=disagreements,
        countdown_audits=countdown_audits,
        glossary_proposals=glossary_proposals,
        suspicious_tokens=suspicious_tokens,
        model_comparison=model_comparison,
        out_path=out_dir / "review_workbench.html",
    )

    return model_comparison
