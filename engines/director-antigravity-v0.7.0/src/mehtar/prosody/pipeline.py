"""End-to-end CPU-only Phase 4 Speech Rhythm & Prosody pipeline (v0.4.0).

Strict invariants:
- Reads ONLY acoustic 16kHz mono PCM WAVs, Phase 1 rational frame maps, and raw
  acoustic Silero VAD spans/gaps (ZERO unverified ASR text, ZERO Gemini report).
- NEVER modifies raw inputs or earlier phase outputs.
- NEVER applies cuts, effects, typography, or take selection.
- NEVER guesses speaker identity (`speaker_label = "UNKNOWN"`).
- Human-dependent accuracy metrics stay `NOT_ASSESSED` until CSV review.
"""

from __future__ import annotations

import csv
import importlib.metadata
import json
import os
import re
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..benchmark import collect_host_profile
from ..hashing import sha256_file
from ..speech.evidence import extract_wav_snippet
from ..speech.frame_mapper import load_source_frame_map
from . import PHASE4_VERSION
from .evaluator import evaluate_prosody_human_csv
from .events import detect_prosody_events_and_cues
from .features import extract_clip_prosody, load_wav_mono_float
from .plots import render_prosody_chart
from .workbench import build_prosody_workbench_html

_FORBIDDEN_TRUE_FLAGS = (
    "use_unverified_asr_text",
    "apply_cuts_or_effects",
    "choose_takes",
    "guess_speaker_identity",
    "allow_paid_apis",
    "allow_external_upload",
    "allow_gemini_as_reference",
)


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _rel_or_posix(target: Path, base: Path) -> str:
    return Path(os.path.relpath(target.resolve(), base.resolve())).as_posix()


def _select_positive_samples(events: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Select diverse positive rhythm/emphasis events for inspectable WAV evidence."""
    priority = [
        "acoustic_emphasis_peak",
        "phrase_boundary_candidate",
        "speech_beat_onset",
        "breath_candidate",
        "pause_long",
        "pause_medium",
        "speech_rate_change",
        "pause_short",
    ]
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    # First pick at most 2 emphasis peaks, then 1 per remaining type, then fill remaining quota by confidence.
    for etype in priority:
        cap = 2 if etype == "acoustic_emphasis_peak" else 1
        bucket = [e for e in events if e["event_type"] == etype and e["category"] in {"emphasis", "rhythm"}]
        bucket.sort(key=lambda e: (-(e["confidence"] or 0.0), e["start_sec"]))
        for item in bucket[:cap]:
            if len(selected) >= limit:
                return selected
            if item["event_id"] not in seen:
                selected.append(item)
                seen.add(item["event_id"])
    rest = [e for e in events if e["category"] in {"emphasis", "rhythm"} and e["event_id"] not in seen]
    rest.sort(key=lambda e: (-(e["confidence"] or 0.0), e["start_sec"]))
    for item in rest:
        if len(selected) >= limit:
            break
        selected.append(item)
        seen.add(item["event_id"])
    return sorted(selected, key=lambda e: (e["start_sec"], e["event_id"]))


def _select_unknown_samples(events: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    unk = [e for e in events if e["category"] == "unknown_quarantine"]
    selected: list[dict[str, Any]] = []
    seen_types: set[str] = set()
    for e in unk:
        if len(selected) >= limit:
            return selected
        if e["event_type"] not in seen_types:
            selected.append(e)
            seen_types.add(e["event_type"])
    for e in unk:
        if len(selected) >= limit:
            break
        if e not in selected:
            selected.append(e)
    return sorted(selected, key=lambda e: (e["start_sec"], e["event_id"]))


def run_phase4_prosody_pipeline(
    *,
    manifest_path: Path,
    config_path: Path,
    out_dir: Path,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run Phase 4 acoustic rhythm & prosody pipeline on manifest sources."""
    root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for flag in _FORBIDDEN_TRUE_FLAGS:
        if cfg.get(flag) is True:
            raise ValueError(f"Policy violation: '{flag}' must remain false in Phase 4.")

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Load strictly acoustic Silero VAD raw spans/gaps (never touch ASR text).
    vad_rel = cfg.get("vad_policy", {}).get("vad_cache_path", "workspace/phase2/_cache/vad.json")
    vad_cache_path = Path(vad_rel)
    if not vad_cache_path.is_absolute():
        vad_cache_path = root / vad_cache_path
    if not vad_cache_path.exists():
        raise FileNotFoundError(f"Acoustic VAD cache not found: {vad_cache_path}")
    vad_doc = json.loads(vad_cache_path.read_text(encoding="utf-8"))
    vad_by_source = vad_doc.get("vad_by_source", {})

    out_dir = out_dir.resolve()
    feat_dir = out_dir / "features"
    plot_dir = out_dir / "evidence" / "plots"
    audio_ev_dir = out_dir / "evidence" / "audio"
    for d in (out_dir, feat_dir, plot_dir, audio_ev_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Pre-run SHA256 verification of raw sources.
    raw_hashes_before: dict[str, str] = {}
    for src in manifest["sources"]:
        sid = src["source_id"]
        raw_p = Path(src["path"])
        if not raw_p.exists():
            raise FileNotFoundError(f"Raw source missing for {sid}: {raw_p}")
        h = sha256_file(raw_p)
        if h != src["sha256"]:
            raise RuntimeError(f"Raw SHA256 mismatch before Phase 4 on {sid}: {h} != {src['sha256']}")
        raw_hashes_before[sid] = h

    ev_cfg = cfg["events"]
    pad_ms = float(ev_cfg.get("evidence_pad_ms", 300.0))
    max_pos = int(ev_cfg.get("max_positive_wav_per_source", 6))
    max_unk = int(ev_cfg.get("max_unknown_wav_per_source", 4))

    t_all_wall = time.perf_counter()
    t_all_cpu = time.process_time()

    by_source_summary: dict[str, Any] = {}
    all_rhythm_events: list[dict[str, Any]] = []
    all_emphasis_peaks: list[dict[str, Any]] = []
    all_editorial_cues: list[dict[str, Any]] = []
    all_controls: list[dict[str, Any]] = []
    review_items: list[dict[str, Any]] = []
    evidence_index: list[dict[str, Any]] = []
    per_source_bench: dict[str, Any] = {}
    total_audio_dur = 0.0

    for src in manifest["sources"]:
        sid = src["source_id"]
        wav_path = Path(src["audio_16k"]["path"])
        fmap_path = Path(src["frame_map_path"])
        fps_str = src["probe"]["video"].get("r_frame_rate")

        s_wall0 = time.perf_counter()
        s_cpu0 = time.process_time()

        samples, sr = load_wav_mono_float(wav_path)
        expected_sr = int(cfg["audio"].get("sample_rate", 16000))
        if sr != expected_sr:
            raise ValueError(f"Expected {expected_sr} Hz WAV for {sid}, got {sr} Hz")

        fmap = load_source_frame_map(sid, fmap_path, fps_rational_str=fps_str)

        # Pass strictly acoustic span tuples & raw gaps — zero text fields.
        raw_vad_full = vad_by_source.get(sid)
        raw_vad_acoustic: dict[str, Any] | None = None
        raw_spans: list[tuple[float, float]] | None = None
        if raw_vad_full is not None:
            raw_spans = [(float(sp["start_sec"]), float(sp["end_sec"])) for sp in raw_vad_full.get("raw_segments", [])]
            raw_vad_acoustic = {
                "raw_segments": [
                    {"start_sec": float(sp["start_sec"]), "end_sec": float(sp["end_sec"])}
                    for sp in raw_vad_full.get("raw_segments", [])
                ],
                "raw_gaps": [
                    {
                        "start_sec": float(g["start_sec"]),
                        "end_sec": float(g["end_sec"]),
                        "duration_ms": float(g["duration_ms"]),
                        "position": g.get("position"),
                        "rms_dbfs": float(g["rms_dbfs"]),
                        "high_band_ratio": float(g.get("high_band_ratio", 0.0)),
                    }
                    for g in raw_vad_full.get("raw_gaps", [])
                ],
            }

        prosody = extract_clip_prosody(samples=samples, sr=sr, raw_vad_spans=raw_spans, cfg=cfg)
        events, cues, controls = detect_prosody_events_and_cues(
            source_id=sid,
            prosody=prosody,
            raw_vad_info=raw_vad_acoustic,
            fmap=fmap,
            cfg=cfg,
        )

        # Save per-10ms acoustic features JSONL.
        jsonl_path = feat_dir / f"{sid}.prosody.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as jfh:
            for row in prosody["frames"]:
                jfh.write(json.dumps({"source_id": sid, **row}, ensure_ascii=False) + "\n")

        # Select balanced evidence WAV snippets: positive + UNKNOWN + controls.
        pos_sel = _select_positive_samples(events, limit=max_pos)
        unk_sel = _select_unknown_samples(events, limit=max_unk)
        ev_to_rel: dict[str, str] = {}

        for grp_name, bucket in (("positive", pos_sel), ("unknown_quarantine", unk_sel), ("control_negative", controls)):
            for rec in bucket:
                eid = rec["event_id"]
                wav_out = audio_ev_dir / f"{eid}.wav"
                snip = extract_wav_snippet(
                    src_wav=wav_path,
                    out_wav=wav_out,
                    start_sec=rec["start_sec"],
                    end_sec=rec["end_sec"],
                    pad_ms=pad_ms,
                )
                rel_wav = _rel_or_posix(wav_out, out_dir)
                rec["evidence_id"] = eid
                ev_to_rel[eid] = rel_wav
                evidence_index.append(
                    {
                        "evidence_id": eid,
                        "source_id": sid,
                        "group": grp_name,
                        "event_type": rec["event_type"],
                        "path": snip["audio_evidence_path"],
                        "rel_path": rel_wav,
                        "snippet_start_sec": snip["snippet_start_sec"],
                        "snippet_end_sec": snip["snippet_end_sec"],
                        "size_bytes": snip["size_bytes"],
                    }
                )
                review_items.append(
                    {
                        "event_id": eid,
                        "source_id": sid,
                        "category": rec["category"],
                        "event_type": rec["event_type"],
                        "start_sec": rec["start_sec"],
                        "end_sec": rec["end_sec"],
                        "start_frame": rec["start_frame"],
                        "end_frame_exclusive": rec["end_frame_exclusive"],
                        "start_pts": rec["start_pts"],
                        "end_pts": rec["end_pts"],
                        "speaker_label": rec["speaker_label"],
                        "confidence": rec["confidence"],
                        "audio_evidence_rel": rel_wav,
                    }
                )

        # Render 4-panel chart.
        plot_path = plot_dir / f"{sid}_prosody.png"
        render_prosody_chart(
            source_id=sid,
            samples=samples,
            sr=sr,
            prosody=prosody,
            events=events,
            out_path=plot_path,
        )
        plot_rel = _rel_or_posix(plot_path, out_dir)
        full_audio_rel = _rel_or_posix(wav_path, out_dir)

        s_wall = round(time.perf_counter() - s_wall0, 4)
        s_cpu = round(time.process_time() - s_cpu0, 4)
        dur = float(prosody["duration_sec"])
        total_audio_dur += dur

        emph_list = [e for e in events if e["event_type"] == "acoustic_emphasis_peak"]
        unk_list = [e for e in events if e["category"] == "unknown_quarantine"]
        pause_list = [e for e in events if e["event_type"].startswith("pause_")]
        beat_list = [e for e in events if e["event_type"] == "speech_beat_onset"]
        phrase_list = [e for e in events if e["event_type"] == "phrase_boundary_candidate"]
        breath_list = [e for e in events if e["event_type"] == "breath_candidate"]
        rate_list = [e for e in events if e["event_type"] == "speech_rate_change"]

        counts = {
            "total_events": len(events),
            "emphasis_peaks": len(emph_list),
            "beats": len(beat_list),
            "pauses": len(pause_list),
            "phrase_boundaries": len(phrase_list),
            "breath_candidates": len(breath_list),
            "rate_changes": len(rate_list),
            "unknown_quarantine": len(unk_list),
            "editorial_cues": len(cues),
            "control_windows": len(controls),
            "onsets_total": len(prosody["onset_times_sec"]),
        }

        by_source_summary[sid] = {
            "source_id": sid,
            "audio_path": str(wav_path.resolve()),
            "full_audio_rel": full_audio_rel,
            "plot_rel": plot_rel,
            "features_jsonl_rel": _rel_or_posix(jsonl_path, out_dir),
            "frame_map_path": str(fmap_path.resolve()),
            "time_base": src["probe"]["video"]["time_base"],
            "fps_rational": fps_str,
            "video_frame_count": fmap.frame_count,
            "sample_rate": sr,
            "duration_sec": dur,
            "hop_ms": prosody["hop_ms"],
            "feature_frame_count": prosody["frame_count"],
            "baseline": prosody["baseline"],
            "counts": counts,
            "rate_curve": prosody["rate_curve"],
            "onset_times_sec": prosody["onset_times_sec"],
            "speaker_label": "UNKNOWN",
            "semantic_emphasis_status": "NOT_ASSESSED",
            "emotion_intent_status": "NOT_ASSESSED",
        }

        per_source_bench[sid] = {
            "audio_duration_sec": dur,
            "wall_sec": s_wall,
            "cpu_sec": s_cpu,
            "rtf": round(s_wall / max(1e-6, dur), 4),
            "events_emitted": len(events),
            "cues_emitted": len(cues),
            "evidence_wavs_written": len(ev_to_rel),
            "plot_size_bytes": plot_path.stat().st_size,
        }

        all_rhythm_events.extend(events)
        all_emphasis_peaks.extend(emph_list)
        all_editorial_cues.extend(cues)
        all_controls.extend(controls)

    total_wall = round(time.perf_counter() - t_all_wall, 4)
    total_cpu = round(time.process_time() - t_all_cpu, 4)
    peak_rss = _peak_rss_mb()

    # Post-run SHA256 verification of raw sources.
    raw_unchanged = True
    for src in manifest["sources"]:
        sid = src["source_id"]
        if sha256_file(Path(src["path"])) != raw_hashes_before[sid]:
            raw_unchanged = False
            raise RuntimeError(f"Raw source changed during Phase 4: {sid}")

    policy_block = {
        "execution_mode": "CPU_ONLY",
        "use_unverified_asr_text": False,
        "apply_cuts_or_effects": False,
        "choose_takes": False,
        "guess_speaker_identity": False,
        "allow_paid_apis": False,
        "allow_external_upload": False,
        "allow_gemini_as_reference": False,
        "raw_sources_unchanged": raw_unchanged,
        "vad_input_scope": "ACOUSTIC_SILERO_RAW_SPANS_AND_GAPS_ONLY",
    }

    prosody_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE4_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": policy_block,
        "by_source": by_source_summary,
    }
    rhythm_events_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE4_VERSION,
        "policy": policy_block,
        "total_events": len(all_rhythm_events),
        "total_controls": len(all_controls),
        "events": all_rhythm_events,
        "control_windows": all_controls,
    }
    emphasis_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE4_VERSION,
        "policy": policy_block,
        "semantic_emphasis_status": "NOT_ASSESSED",
        "emotion_intent_status": "NOT_ASSESSED",
        "note": "Acoustic prominence and non-destructive timing hooks only. Zero cuts, typography, motion, or SFX applied.",
        "emphasis_peak_count": len(all_emphasis_peaks),
        "editorial_cue_count": len(all_editorial_cues),
        "acoustic_emphasis_peaks": all_emphasis_peaks,
        "editorial_cue_candidates": all_editorial_cues,
    }

    not_assessed_metrics = {
        "precision": "NOT_ASSESSED",
        "recall": "NOT_ASSESSED",
        "f1": "NOT_ASSESSED",
        "median_boundary_error_ms": "NOT_ASSESSED",
        "p95_boundary_error_ms": "NOT_ASSESSED",
        "semantic_emphasis_accuracy": "NOT_ASSESSED",
        "emotion_intent_accuracy": "NOT_ASSESSED",
        "speaker_diarization_or_identity": "NOT_ASSESSED",
        "take_selection_or_cuts": "NOT_ASSESSED",
    }

    benchmark_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE4_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "CPU_ONLY",
        "policy": policy_block,
        "host_profile": collect_host_profile(),
        "packages": {
            "librosa": _pkg_version("librosa"),
            "scipy": _pkg_version("scipy"),
            "numpy": _pkg_version("numpy"),
            "soundfile": _pkg_version("soundfile"),
            "matplotlib": _pkg_version("matplotlib"),
            "numba": _pkg_version("numba"),
        },
        "total_audio_duration_sec": round(total_audio_dur, 4),
        "total_wall_sec": total_wall,
        "total_cpu_sec": total_cpu,
        "overall_rtf": round(total_wall / max(1e-6, total_audio_dur), 4),
        "peak_rss_mb": peak_rss,
        "per_source": per_source_bench,
        "evidence_wav_count": len(evidence_index),
        "review_csv_rows": len(review_items),
        "not_assessed_metrics": not_assessed_metrics,
    }

    # Write JSON deliverables.
    (out_dir / "prosody.json").write_text(json.dumps(prosody_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "rhythm_events.json").write_text(json.dumps(rhythm_events_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "emphasis_candidates.json").write_text(json.dumps(emphasis_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "benchmark.json").write_text(json.dumps(benchmark_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "evidence" / "evidence_index.json").write_text(json.dumps(evidence_index, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write UTF-8-BOM review CSV with strictly blank human columns.
    csv_path = out_dir / "prosody_ground_truth_review.csv"
    cols = [
        "event_id",
        "source_id",
        "category",
        "event_type",
        "start_sec",
        "end_sec",
        "start_frame",
        "end_frame_exclusive",
        "speaker_label",
        "confidence",
        "audio_evidence_rel",
        "human_verdict",
        "human_start_ms_verified",
        "human_end_ms_verified",
        "notes",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as cfh:
        writer = csv.DictWriter(cfh, fieldnames=cols)
        writer.writeheader()
        for it in review_items:
            writer.writerow(
                {
                    "event_id": it["event_id"],
                    "source_id": it["source_id"],
                    "category": it["category"],
                    "event_type": it["event_type"],
                    "start_sec": it["start_sec"],
                    "end_sec": it["end_sec"],
                    "start_frame": it["start_frame"],
                    "end_frame_exclusive": it["end_frame_exclusive"],
                    "speaker_label": it["speaker_label"],
                    "confidence": "" if it["confidence"] is None else it["confidence"],
                    "audio_evidence_rel": it["audio_evidence_rel"],
                    "human_verdict": "",
                    "human_start_ms_verified": "",
                    "human_end_ms_verified": "",
                    "notes": "",
                }
            )

    eval_doc = evaluate_prosody_human_csv(csv_path)
    (out_dir / "prosody_evaluation.json").write_text(json.dumps(eval_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    wb_path = out_dir / "review_prosody_workbench.html"
    build_prosody_workbench_html(
        prosody_summary=prosody_doc,
        review_items=review_items,
        editorial_cues=all_editorial_cues,
        benchmark=benchmark_doc,
        out_path=wb_path,
    )

    # Verify zero broken local media references and zero external http(s) URLs.
    wb_text = wb_path.read_text(encoding="utf-8")
    if re.search(r"https?://", wb_text, re.IGNORECASE):
        raise RuntimeError("Workbench HTML contains an external URL; Phase 4 must remain offline.")
    missing_refs: list[str] = []
    for sid, info in by_source_summary.items():
        for rel_p in (info["full_audio_rel"], info["plot_rel"]):
            if not (out_dir / rel_p).exists():
                missing_refs.append(rel_p)
    for it in review_items:
        rel_p = it["audio_evidence_rel"]
        if rel_p and not (out_dir / rel_p).exists():
            missing_refs.append(rel_p)
    if missing_refs:
        raise RuntimeError(f"Broken relative media links in Phase 4 workbench: {missing_refs[:5]}")

    return {
        "status": "COMPLETE",
        "engine_version": PHASE4_VERSION,
        "sources_count": len(by_source_summary),
        "total_events": len(all_rhythm_events),
        "emphasis_peaks": len(all_emphasis_peaks),
        "editorial_cues": len(all_editorial_cues),
        "control_windows": len(all_controls),
        "evidence_wavs": len(evidence_index),
        "review_csv_rows": len(review_items),
        "total_wall_sec": total_wall,
        "peak_rss_mb": peak_rss,
        "raw_sources_unchanged": raw_unchanged,
        "evaluation_status": eval_doc["status"],
        "out_dir": str(out_dir),
    }
