"""End-to-end CPU-only Phase 5 Take Comparison Intelligence pipeline (v0.5.0).

Strict invariants:
- Consumes real outputs from Phases 0-4 WITHOUT mutating any prior workspace or raw rush.
- Zero paid APIs, zero external uploads, zero Gemini report, zero cuts/timelines/renders.
- Propagates Phase 4 uncertainty (F0 >= 498 Hz ceiling & C1517 elevated noise floor)
  and Phase 3 uncertainty (red-glasses glare UNKNOWN gaze, proxy 8-bit clipping).
- Outputs strictly suggestions (`applied: false`, `is_definitive_winner: false`).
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
from ..speech.evidence import extract_frame_png, extract_wav_snippet
from . import PHASE5_VERSION
from .evaluator import evaluate_takes_human_csv
from .grouping import build_take_groups
from .scoring import compute_take_evidence_metrics, score_and_rank_group
from .text_norm import load_brand_terms_from_glossary
from .workbench import build_take_workbench_html


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _rel_posix(target: Path, base: Path) -> str:
    return Path(os.path.relpath(target.resolve(), base.resolve())).as_posix()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_phase5_takes_pipeline(
    *,
    config_path: Path,
    out_dir: Path,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    pol = cfg.get("policy", {})
    for forbidden in (
        "allow_paid_apis",
        "allow_external_upload",
        "allow_gemini_as_reference",
        "apply_cuts_or_effects",
        "build_timeline_or_render",
        "auto_select_final_take",
        "guess_speaker_identity",
    ):
        if pol.get(forbidden) is True:
            raise ValueError(f"Policy violation: '{forbidden}' must remain false in Phase 5.")

    def _p(rel: str) -> Path:
        pp = Path(rel)
        return pp if pp.is_absolute() else (root / pp)

    inp = cfg["inputs"]
    manifest_path = _p(inp["manifest_path"])
    p21_dir = _p(inp["phase2_1_dir"])
    p3_dir = _p(inp["phase3_dir"])
    p4_dir = _p(inp["phase4_dir"])
    glossary_path = _p(inp["glossary_path"])
    ref_beats_path = _p(inp["reference_beats_path"])

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    segments = json.loads((p21_dir / "segments_hardened.json").read_text(encoding="utf-8"))
    countdowns = json.loads((p21_dir / "countdown_audits.json").read_text(encoding="utf-8"))
    suspicious_tokens = json.loads((p21_dir / "suspicious_tokens.json").read_text(encoding="utf-8"))
    disagreements = json.loads((p21_dir / "disagreements.json").read_text(encoding="utf-8"))
    words_all = json.loads((p21_dir / "words_local_aligned.json").read_text(encoding="utf-8"))

    # Note: words_local_aligned may contain rows lacking top-level source_id if keyed differently; handle defensively.
    words_by_source: dict[str, list[dict[str, Any]]] = {}
    if isinstance(words_all, list):
        for w in words_all:
            sid_w = w.get("source_id")
            if sid_w:
                words_by_source.setdefault(sid_w, []).append(w)

    vision_events = json.loads((p3_dir / "vision_events.json").read_text(encoding="utf-8"))
    if isinstance(vision_events, dict):
        vision_events = vision_events.get("events", [])
    prosody_doc = json.loads((p4_dir / "prosody.json").read_text(encoding="utf-8"))
    rhythm_doc = json.loads((p4_dir / "rhythm_events.json").read_text(encoding="utf-8"))
    rhythm_events = rhythm_doc.get("events", []) if isinstance(rhythm_doc, dict) else rhythm_doc

    ref_doc = yaml.safe_load(ref_beats_path.read_text(encoding="utf-8")) if ref_beats_path.exists() else {}
    ref_beats = ref_doc.get("beats", [])
    brand_terms = load_brand_terms_from_glossary(glossary_path)

    # Pre-run raw SHA256 verification.
    raw_hashes_before: dict[str, str] = {}
    expected_fps: dict[str, str] = {}
    source_wav_map: dict[str, Path] = {}
    source_proxy_map: dict[str, Path] = {}
    for src in manifest["sources"]:
        sid = src["source_id"]
        raw_p = Path(src["path"])
        if not raw_p.exists():
            raise FileNotFoundError(f"Missing raw rush for {sid}: {raw_p}")
        h = sha256_file(raw_p)
        if h != src["sha256"]:
            raise RuntimeError(f"SHA256 mismatch before Phase 5 on {sid}: {h} != {src['sha256']}")
        raw_hashes_before[sid] = h
        expected_fps[sid] = src["probe"]["video"]["r_frame_rate"]
        source_wav_map[sid] = Path(src["audio_16k"]["path"])
        # Extract evidence frame PNG from lightweight proxy (same PTS/frame index, 0.000ms error per Phase 1).
        source_proxy_map[sid] = Path(src["proxy"]["path"])

    out_dir = out_dir.resolve()
    ev_aud_dir = out_dir / "evidence" / "audio"
    ev_frm_dir = out_dir / "evidence" / "frames"
    for d in (out_dir, ev_aud_dir, ev_frm_dir):
        d.mkdir(parents=True, exist_ok=True)

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    groups, non_take_items, timebase_errors = build_take_groups(
        segments=segments,
        countdowns=countdowns,
        suspicious_tokens=suspicious_tokens,
        disagreements=disagreements,
        ref_beats=ref_beats,
        brand_terms=brand_terms,
        expected_fps_by_source=expected_fps,
        cfg=cfg,
    )

    # Load per-source JSONL streams once.
    prosody_frames_by_src = {sid: _load_jsonl(p4_dir / "features" / f"{sid}.prosody.jsonl") for sid in expected_fps}
    landmarks_by_src = {sid: _load_jsonl(p3_dir / "landmarks" / f"{sid}.landmarks.jsonl") for sid in expected_fps}

    pad_ms = float(cfg["scoring_uncalibrated"]["thresholds"].get("evidence_audio_pad_ms", 350.0))
    evidence_index: list[dict[str, Any]] = []
    ranked_groups: list[dict[str, Any]] = []
    pairwise_flat: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []

    for grp in groups:
        metrics_by_take: dict[str, dict[str, Any]] = {}
        for t in grp["takes"]:
            sid = t["source_id"]
            s_sec, e_sec = float(t["start_sec"]), float(t["end_sec"])
            w_in = [
                w for w in words_by_source.get(sid, [])
                if min(e_sec, float(w.get("end_sec", 0.0))) > max(s_sec, float(w.get("start_sec", 0.0)))
            ]
            metrics_by_take[t["take_id"]] = compute_take_evidence_metrics(
                take=t,
                prosody_frames=prosody_frames_by_src.get(sid),
                prosody_baseline=(prosody_doc.get("by_source", {}).get(sid, {}) or {}).get("baseline"),
                rhythm_events=rhythm_events,
                landmark_frames=landmarks_by_src.get(sid),
                vision_events=vision_events,
                words_in_take=w_in,
                cfg=cfg,
            )

        ranked_g = score_and_rank_group(group=grp, metrics_by_take=metrics_by_take, cfg=cfg)

        # Extract WAV snippet + midpoint PNG evidence for every ranked take.
        for rt in ranked_g["ranking"]:
            tid = rt["take_id"]
            sid = rt["source_id"]
            wav_out = ev_aud_dir / f"{tid}.wav"
            snip = extract_wav_snippet(
                src_wav=source_wav_map[sid],
                out_wav=wav_out,
                start_sec=rt["start_sec"],
                end_sec=rt["end_sec"],
                pad_ms=pad_ms,
            )
            mid_frame = (int(rt["start_frame"]) + int(rt["end_frame_exclusive"])) // 2
            png_out = ev_frm_dir / f"{tid}_f{mid_frame:04d}.png"
            extract_frame_png(source_proxy_map[sid], png_out, mid_frame)

            aud_rel = _rel_posix(wav_out, out_dir)
            frm_rel = _rel_posix(png_out, out_dir)
            rt["evidence_audio_rel"] = aud_rel
            rt["evidence_frame_rel"] = frm_rel
            rt["evidence_frame_index"] = mid_frame
            evidence_index.append(
                {
                    "take_id": tid,
                    "group_id": grp["group_id"],
                    "source_id": sid,
                    "audio_rel": aud_rel,
                    "frame_rel": frm_rel,
                    "frame_index": mid_frame,
                    "snippet_start_sec": snip["snippet_start_sec"],
                    "snippet_end_sec": snip["snippet_end_sec"],
                }
            )
            sc = rt["scores_uncalibrated"]
            review_rows.append(
                {
                    "group_id": grp["group_id"],
                    "take_id": tid,
                    "source_id": sid,
                    "take_category": rt["take_category"],
                    "comparison_verdict": rt["comparison_verdict"],
                    "start_sec": rt["start_sec"],
                    "end_sec": rt["end_sec"],
                    "start_frame": rt["start_frame"],
                    "end_frame_exclusive": rt["end_frame_exclusive"],
                    "composite_uncalibrated": sc["composite_0_100"],
                    "delivery_uncalibrated": sc["delivery_expression_0_100"],
                    "content_uncalibrated": sc["content_integrity_0_100"],
                    "visual_uncalibrated": sc["visual_quality_0_100"],
                    "data_coverage_ratio": rt["data_coverage"]["overall_ratio"],
                    "speaker_label": "UNKNOWN",
                }
            )

        for pw in grp["pairwise_links"]:
            pairwise_flat.append({"group_id": grp["group_id"], **pw})
        ranked_groups.append(ranked_g)

    wall_sec = round(time.perf_counter() - t_wall0, 4)
    cpu_sec = round(time.process_time() - t_cpu0, 4)
    peak_rss = _peak_rss_mb()

    # Post-run raw SHA256 check.
    for src in manifest["sources"]:
        sid = src["source_id"]
        if sha256_file(Path(src["path"])) != raw_hashes_before[sid]:
            raise RuntimeError(f"Raw rush mutated during Phase 5: {sid}")

    policy_block = {
        "execution_mode": "CPU_ONLY",
        "allow_paid_apis": False,
        "allow_external_upload": False,
        "allow_gemini_as_reference": False,
        "apply_cuts_or_effects": False,
        "build_timeline_or_render": False,
        "auto_select_final_take": False,
        "guess_speaker_identity": False,
        "raw_sources_unchanged": True,
        "reference_beats_origin": ref_doc.get("reference_origin", "NONE"),
        "is_full_verbatim_script": bool(ref_doc.get("is_full_verbatim_script", False)),
    }

    take_groups_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE5_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": policy_block,
        "group_count": len(groups),
        "total_takes": sum(g["take_count"] for g in groups),
        "non_take_items": non_take_items,
        "timebase_errors": timebase_errors,
        "groups": groups,
    }
    take_comparison_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE5_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_status": cfg.get("calibration_status", "UNCALIBRATED_INITIAL_HEURISTIC"),
        "policy": policy_block,
        "pairwise_count": len(pairwise_flat),
        "pairwise_comparisons": pairwise_flat,
        "phase4_uncertainties_propagated": {
            "f0_ceiling_500hz_check_active": True,
            "ambient_noise_floor_warn_dbfs": cfg["scoring_uncalibrated"]["thresholds"]["ambient_noise_floor_warn_dbfs"],
            "semantic_emphasis_status": "NOT_ASSESSED",
            "emotion_intent_status": "NOT_ASSESSED",
        },
        "phase3_uncertainties_propagated": {
            "red_glasses_gaze_unknown_never_penalized": True,
            "normal_blink_never_penalized": True,
            "quality_basis": "PROXY_8BIT_ESTIMATE_NOT_4K_SUPERWHITE_RECOVERY",
        },
    }
    candidate_rankings_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE5_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_status": cfg.get("calibration_status", "UNCALIBRATED_INITIAL_HEURISTIC"),
        "policy": policy_block,
        "applied": False,
        "definitive_winners_count": 0,
        "groups": ranked_groups,
    }
    benchmark_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE5_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "CPU_ONLY",
        "calibration_status": cfg.get("calibration_status", "UNCALIBRATED_INITIAL_HEURISTIC"),
        "policy": policy_block,
        "host_profile": collect_host_profile(),
        "packages": {
            "rapidfuzz": _pkg_version("rapidfuzz"),
            "PyYAML": _pkg_version("PyYAML"),
            "jsonschema": _pkg_version("jsonschema"),
        },
        "wall_sec": wall_sec,
        "cpu_sec": cpu_sec,
        "peak_rss_mb": peak_rss,
        "group_count": len(groups),
        "total_takes_ranked": len(review_rows),
        "non_take_items_isolated": len(non_take_items),
        "evidence_items_written": len(evidence_index),
        "timebase_errors_count": len(timebase_errors),
        "not_assessed_metrics": {
            "grouping_accuracy": "NOT_ASSESSED",
            "preferred_candidate_agreement": "NOT_ASSESSED",
            "semantic_delivery_validation": "NOT_ASSESSED",
            "emotion_intent_accuracy": "NOT_ASSESSED",
            "lip_sync_feasibility": "NOT_ASSESSED",
            "speaker_identity": "NOT_ASSESSED",
        },
    }

    (out_dir / "take_groups.json").write_text(json.dumps(take_groups_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "take_comparison.json").write_text(json.dumps(take_comparison_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "candidate_rankings.json").write_text(json.dumps(candidate_rankings_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "benchmark.json").write_text(json.dumps(benchmark_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "evidence" / "evidence_index.json").write_text(json.dumps(evidence_index, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write UTF-8-BOM ground_truth_review.csv with strictly blank human columns.
    csv_path = out_dir / "ground_truth_review.csv"
    cols = [
        "group_id", "take_id", "source_id", "take_category", "comparison_verdict",
        "start_sec", "end_sec", "start_frame", "end_frame_exclusive",
        "composite_uncalibrated", "delivery_uncalibrated", "content_uncalibrated", "visual_uncalibrated",
        "data_coverage_ratio", "speaker_label",
        "human_verdict", "human_preferred_take_id", "human_equivalence_verified", "notes",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as cfh:
        w = csv.DictWriter(cfh, fieldnames=cols)
        w.writeheader()
        for r in review_rows:
            w.writerow({**r, "human_verdict": "", "human_preferred_take_id": "", "human_equivalence_verified": "", "notes": ""})

    eval_doc = evaluate_takes_human_csv(csv_path)
    (out_dir / "takes_evaluation.json").write_text(json.dumps(eval_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    wb_path = out_dir / "review_take_workbench.html"
    build_take_workbench_html(
        comparison_doc=take_comparison_doc,
        rankings_doc=candidate_rankings_doc,
        non_take_items=non_take_items,
        benchmark_doc=benchmark_doc,
        review_rows=review_rows,
        out_path=wb_path,
    )

    wb_text = wb_path.read_text(encoding="utf-8")
    if re.search(r"https?://", wb_text, re.IGNORECASE):
        raise RuntimeError("External URL found in Phase 5 offline HTML workbench.")
    for ev_it in evidence_index:
        if not (out_dir / ev_it["audio_rel"]).exists() or not (out_dir / ev_it["frame_rel"]).exists():
            raise RuntimeError(f"Missing evidence asset for {ev_it['take_id']}")

    return {
        "status": "COMPLETE",
        "engine_version": PHASE5_VERSION,
        "calibration_status": cfg.get("calibration_status"),
        "group_count": len(groups),
        "total_takes_ranked": len(review_rows),
        "non_take_items": len(non_take_items),
        "timebase_errors": len(timebase_errors),
        "evidence_items": len(evidence_index),
        "wall_sec": wall_sec,
        "peak_rss_mb": peak_rss,
        "raw_sources_unchanged": True,
        "applied": False,
        "definitive_winners_count": 0,
        "evaluation_status": eval_doc["status"],
        "out_dir": str(out_dir),
    }
