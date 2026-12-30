"""End-to-end CPU-only Phase 6 Multimodal Evidence Fusion pipeline (v0.6.0).

Strictly read-only over Phases 0-5 outputs and raw rushes.
Zero edits, zero cuts, zero take deletion, zero final selection, zero OTIO, zero render.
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
from ..takes.text_norm import load_brand_terms_from_glossary
from . import PHASE6_VERSION
from .conflicts import build_conflict_register
from .evaluator import evaluate_fusion_human_csv
from .fusion import build_multimodal_fusion_beats
from .semantics import build_semantic_beats_from_groups
from .timeline import build_unified_evidence_timeline, merge_words_with_source_ids
from .workbench import build_fusion_workbench_html


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _rel_posix(target: Path, base: Path) -> str:
    return Path(os.path.relpath(target.resolve(), base.resolve())).as_posix()


def run_phase6_fusion_pipeline(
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
        "apply_cuts_or_edits",
        "delete_takes",
        "auto_select_final_take",
        "build_otio_or_timeline",
        "render_video",
        "guess_speaker_identity",
    ):
        if pol.get(forbidden) is True:
            raise ValueError(f"Policy violation: '{forbidden}' must remain false in Phase 6.")

    def _p(rel: str) -> Path:
        pp = Path(rel)
        return pp if pp.is_absolute() else (root / pp)

    inp = cfg["inputs"]
    manifest = json.loads(_p(inp["manifest_path"]).read_text(encoding="utf-8"))
    p2_dir = _p(inp["phase2_dir"])
    p21_dir = _p(inp["phase2_1_dir"])
    p3_dir = _p(inp["phase3_dir"])
    p4_dir = _p(inp["phase4_dir"])
    p5_dir = _p(inp["phase5_dir"])

    words_p2 = json.loads((p2_dir / "words.json").read_text(encoding="utf-8"))
    words_p21 = json.loads((p21_dir / "words_local_aligned.json").read_text(encoding="utf-8"))
    segments_hard = json.loads((p21_dir / "segments_hardened.json").read_text(encoding="utf-8"))
    raw_3way = json.loads((p21_dir / "raw_3way_transcripts.json").read_text(encoding="utf-8"))
    disagreements = json.loads((p21_dir / "disagreements.json").read_text(encoding="utf-8"))
    glossary_log = json.loads((p21_dir / "glossary_corrections_log.json").read_text(encoding="utf-8"))
    countdowns = json.loads((p21_dir / "countdown_audits.json").read_text(encoding="utf-8"))
    susp_tokens = json.loads((p21_dir / "suspicious_tokens.json").read_text(encoding="utf-8"))

    vision_events = json.loads((p3_dir / "vision_events.json").read_text(encoding="utf-8"))
    vision_unc = json.loads((p3_dir / "uncertainty.json").read_text(encoding="utf-8")).get("by_source", {})

    prosody_doc = json.loads((p4_dir / "prosody.json").read_text(encoding="utf-8"))
    rhythm_doc = json.loads((p4_dir / "rhythm_events.json").read_text(encoding="utf-8"))
    emph_doc = json.loads((p4_dir / "emphasis_candidates.json").read_text(encoding="utf-8"))

    take_groups_doc = json.loads((p5_dir / "take_groups.json").read_text(encoding="utf-8"))
    rankings_doc = json.loads((p5_dir / "candidate_rankings.json").read_text(encoding="utf-8"))
    p5_ev_idx = json.loads((p5_dir / "evidence" / "evidence_index.json").read_text(encoding="utf-8"))

    brand_terms = load_brand_terms_from_glossary(_p(inp["glossary_path"]))
    ref_doc = yaml.safe_load(_p(inp["reference_beats_path"]).read_text(encoding="utf-8"))

    # Pre-run raw SHA256 verification.
    raw_hashes_before: dict[str, str] = {}
    expected_fps: dict[str, str] = {}
    for src in manifest["sources"]:
        sid = src["source_id"]
        raw_p = Path(src["path"])
        h = sha256_file(raw_p)
        if h != src["sha256"]:
            raise RuntimeError(f"Raw SHA256 mismatch before Phase 6 on {sid}: {h} != {src['sha256']}")
        raw_hashes_before[sid] = h
        expected_fps[sid] = src["probe"]["video"]["r_frame_rate"]

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    merged_words, word_merge_warnings = merge_words_with_source_ids(words_p2, words_p21)
    timeline_items, timeline_stats = build_unified_evidence_timeline(
        expected_fps_by_source=expected_fps,
        merged_words=merged_words,
        segments_hardened=segments_hard,
        disagreements=disagreements,
        glossary_log=glossary_log,
        countdown_audits=countdowns,
        suspicious_tokens=susp_tokens,
        vision_events=vision_events if isinstance(vision_events, list) else vision_events.get("events", []),
        rhythm_events=rhythm_doc.get("events", []),
        control_windows=rhythm_doc.get("control_windows", []),
        editorial_cues=emph_doc.get("editorial_cue_candidates", []),
        take_groups=take_groups_doc.get("groups", []),
        non_take_items=take_groups_doc.get("non_take_items", []),
    )

    semantic_beats = build_semantic_beats_from_groups(
        ranked_groups=rankings_doc.get("groups", []),
        raw_3way_by_source=raw_3way,
        brand_terms=brand_terms,
        reference_origin=ref_doc.get("reference_origin", "NONE"),
    )

    conflict_register = build_conflict_register(
        ranked_groups=rankings_doc.get("groups", []),
        disagreements=disagreements,
        timeline_stats=timeline_stats,
        prosody_by_source=prosody_doc.get("by_source", {}),
        vision_uncertainty_by_source=vision_unc,
        phase5_manual_visual_notes=cfg.get("phase5_visual_inspection_notes", []),
    )

    phase4_plots_by_source: dict[str, str] = {}
    for sid, sinfo in prosody_doc.get("by_source", {}).items():
        if sinfo.get("plot_rel"):
            phase4_plots_by_source[sid] = _rel_posix(p4_dir / sinfo["plot_rel"], out_dir)

    fused_beats = build_multimodal_fusion_beats(
        semantic_beats=semantic_beats,
        ranked_groups=rankings_doc.get("groups", []),
        timeline_events=timeline_items,
        conflict_register=conflict_register,
        vision_uncertainty_by_source=vision_unc,
        prosody_by_source=prosody_doc.get("by_source", {}),
        phase5_evidence_index=p5_ev_idx,
        phase4_plots_by_source=phase4_plots_by_source,
    )

    # Build consolidated verified evidence_index.json referencing existing Phase 3/4/5 artifacts.
    evidence_index: list[dict[str, Any]] = []
    for it in p5_ev_idx:
        aud_rel = _rel_posix(p5_dir / it["audio_rel"], out_dir)
        frm_rel = _rel_posix(p5_dir / it["frame_rel"], out_dir)
        evidence_index.append(
            {
                "evidence_id": it["take_id"],
                "kind": "phase5_take_pair",
                "source_id": it["source_id"],
                "group_id": it["group_id"],
                "audio_rel": aud_rel,
                "frame_rel": frm_rel,
                "frame_index": it["frame_index"],
            }
        )
    for sid, plot_rel in sorted(phase4_plots_by_source.items()):
        evidence_index.append({"evidence_id": f"{sid}_PROSODY_PLOT", "kind": "phase4_prosody_chart", "source_id": sid, "plot_rel": plot_rel})
    for ev_ref in json.loads((p3_dir / "overlays_index.json").read_text(encoding="utf-8")):
        png_p = Path(ev_ref["png_path"])
        if png_p.exists():
            evidence_index.append(
                {
                    "evidence_id": f"{ev_ref['source_id']}_{ev_ref['event_label']}_f{ev_ref['frame_index']:04d}",
                    "kind": "phase3_vision_overlay",
                    "source_id": ev_ref["source_id"],
                    "frame_index": ev_ref["frame_index"],
                    "frame_rel": _rel_posix(png_p, out_dir),
                }
            )

    wall_sec = round(time.perf_counter() - t_wall0, 4)
    cpu_sec = round(time.process_time() - t_cpu0, 4)
    peak_rss = _peak_rss_mb()

    # Post-run SHA256 verification.
    for src in manifest["sources"]:
        sid = src["source_id"]
        if sha256_file(Path(src["path"])) != raw_hashes_before[sid]:
            raise RuntimeError(f"Raw rush mutated during Phase 6: {sid}")

    policy_block = {
        "execution_mode": "CPU_ONLY",
        "allow_paid_apis": False,
        "allow_external_upload": False,
        "allow_gemini_as_reference": False,
        "apply_cuts_or_edits": False,
        "delete_takes": False,
        "auto_select_final_take": False,
        "build_otio_or_timeline": False,
        "render_video": False,
        "guess_speaker_identity": False,
        "raw_sources_unchanged": True,
    }

    timeline_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE6_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": policy_block,
        "word_merge_warnings": word_merge_warnings,
        "stats": timeline_stats,
        "events": timeline_items,
    }
    sem_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE6_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": policy_block,
        "semantic_accuracy_status": "NOT_ASSESSED",
        "beats_count": len(semantic_beats),
        "beats": semantic_beats,
    }
    conflict_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE6_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": policy_block,
        "conflict_count": len(conflict_register),
        "blocking_count": sum(1 for c in conflict_register if c["blocks_auto_selection"]),
        "conflicts": conflict_register,
    }
    fusion_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE6_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_status": cfg.get("calibration_status"),
        "policy": policy_block,
        "applied": False,
        "final_takes_selected_count": 0,
        "beats_count": len(fused_beats),
        "editorial_moments_total": sum(len(b["editorial_moment_candidates"]) for b in fused_beats),
        "beats": fused_beats,
    }
    benchmark_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE6_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "CPU_ONLY",
        "policy": policy_block,
        "host_profile": collect_host_profile(),
        "packages": {"PyYAML": _pkg_version("PyYAML"), "jsonschema": _pkg_version("jsonschema")},
        "wall_sec": wall_sec,
        "cpu_sec": cpu_sec,
        "peak_rss_mb": peak_rss,
        "timeline_events_count": timeline_stats["total_events"],
        "semantic_beats_count": len(semantic_beats),
        "fused_beats_count": len(fused_beats),
        "conflicts_count": len(conflict_register),
        "blocking_conflicts_count": conflict_doc["blocking_count"],
        "evidence_index_count": len(evidence_index),
        "word_merge_warnings_count": len(word_merge_warnings),
        "not_assessed_metrics": {
            "semantic_beat_accuracy": "NOT_ASSESSED",
            "conflict_resolution_status": "NOT_ASSESSED",
            "editorial_moment_precision": "NOT_ASSESSED",
            "lip_sync_feasibility": "NOT_ASSESSED",
            "final_take_selection_accuracy": "NOT_ASSESSED",
            "speaker_identity": "NOT_ASSESSED",
            "otio_timeline_and_render": "NOT_ASSESSED_DEFERRED_TO_PHASE_7",
        },
    }

    (out_dir / "evidence_timeline.json").write_text(json.dumps(timeline_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "semantic_beats.json").write_text(json.dumps(sem_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "multimodal_fusion.json").write_text(json.dumps(fusion_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "conflict_register.json").write_text(json.dumps(conflict_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "evidence_index.json").write_text(json.dumps(evidence_index, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "benchmark.json").write_text(json.dumps(benchmark_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Blank UTF-8-BOM human review CSV.
    review_rows = [
        {
            "beat_id": b["beat_id"],
            "group_id": b["group_id"],
            "primary_candidate_role": b["semantic_role_candidates"]["primary_candidate_role"],
            "conflict_count": len(b["conflicts"]),
            "review_required": b["review_required"],
        }
        for b in fused_beats
    ]
    csv_path = out_dir / "ground_truth_review.csv"
    cols = ["beat_id", "group_id", "primary_candidate_role", "conflict_count", "review_required", "human_verdict", "human_semantic_role", "human_selected_take_id", "notes"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as cfh:
        w = csv.DictWriter(cfh, fieldnames=cols)
        w.writeheader()
        for r in review_rows:
            w.writerow({**r, "human_verdict": "", "human_semantic_role": "", "human_selected_take_id": "", "notes": ""})

    eval_doc = evaluate_fusion_human_csv(csv_path)
    (out_dir / "fusion_evaluation.json").write_text(json.dumps(eval_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    wb_path = out_dir / "review_fusion_workbench.html"
    build_fusion_workbench_html(
        fusion_doc=fusion_doc,
        conflicts=conflict_register,
        timeline_stats=timeline_stats,
        benchmark_doc=benchmark_doc,
        review_rows=review_rows,
        out_path=wb_path,
    )

    wb_text = wb_path.read_text(encoding="utf-8")
    if re.search(r"https?://", wb_text, re.IGNORECASE):
        raise RuntimeError("External URL found in Phase 6 offline HTML workbench.")
    for ev_it in evidence_index:
        for k in ("audio_rel", "frame_rel", "plot_rel"):
            rel_p = ev_it.get(k)
            if rel_p and not (out_dir / rel_p).exists():
                raise RuntimeError(f"Broken relative evidence link in Phase 6: {rel_p}")

    return {
        "status": "COMPLETE",
        "engine_version": PHASE6_VERSION,
        "timeline_events": timeline_stats["total_events"],
        "semantic_beats": len(semantic_beats),
        "fused_beats": len(fused_beats),
        "conflicts": len(conflict_register),
        "blocking_conflicts": conflict_doc["blocking_count"],
        "evidence_index_items": len(evidence_index),
        "word_merge_warnings": len(word_merge_warnings),
        "wall_sec": wall_sec,
        "peak_rss_mb": peak_rss,
        "applied": False,
        "final_takes_selected_count": 0,
        "evaluation_status": eval_doc["status"],
        "out_dir": str(out_dir),
    }
