"""End-to-end CPU-only Phase 7 Evidence-Grounded Edit Proposal pipeline (v0.7.0).

Strictly read-only over Phases 0-6 outputs and raw rushes.
Produces draft OTIO timelines (open/round-trip tested with OpenTimelineIO),
dual creative technique maps grounded in real MEHTAR-Standard-Rules-v1.0.json,
decision register, offline HTML workbench, blank human CSV, and SHA256 verification.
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
from . import PHASE7_VERSION
from .builder import build_dual_path_proposals
from .otio_export import build_and_verify_otio_draft
from .standards import load_mehtar_standard
from .validators import validate_edit_proposal
from .workbench import build_edit_workbench_html


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _rel_posix(target: Path, base: Path) -> str:
    return Path(os.path.relpath(target.resolve(), base.resolve())).as_posix()


def run_phase7_proposals_pipeline(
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
        "apply_edits_or_cuts",
        "render_video",
        "auto_select_final_take",
        "apply_effects_in_nle",
        "allow_hybrid_audio_video_without_lipsync",
        "shin_allow_eye_tracker",
        "shin_allow_3d_camera_tracker",
        "shin_allow_arrows",
    ):
        if pol.get(forbidden) is True:
            raise ValueError(f"Policy violation: '{forbidden}' must remain false in Phase 7.")

    def _p(rel: str) -> Path:
        pp = Path(rel)
        return pp if pp.is_absolute() else (root / pp)

    inp = cfg["inputs"]
    standard = load_mehtar_standard(_p(inp["standard_rules_path"]))
    manifest = json.loads(_p(inp["manifest_path"]).read_text(encoding="utf-8"))
    segments_hard = json.loads((_p(inp["phase2_1_dir"]) / "segments_hardened.json").read_text(encoding="utf-8"))
    rankings_doc = json.loads((_p(inp["phase5_dir"]) / "candidate_rankings.json").read_text(encoding="utf-8"))
    p5_ev_idx = json.loads((_p(inp["phase5_dir"]) / "evidence" / "evidence_index.json").read_text(encoding="utf-8"))
    fusion_doc = json.loads((_p(inp["phase6_dir"]) / "multimodal_fusion.json").read_text(encoding="utf-8"))
    conflicts = json.loads((_p(inp["phase6_dir"]) / "conflict_register.json").read_text(encoding="utf-8"))["conflicts"]

    # Build source metadata + verify pre-run raw SHA256.
    source_meta: dict[str, dict[str, Any]] = {}
    raw_hashes_before: dict[str, str] = {}
    for src in manifest["sources"]:
        sid = src["source_id"]
        raw_p = Path(src["path"])
        h = sha256_file(raw_p)
        if h != src["sha256"]:
            raise RuntimeError(f"Raw SHA256 mismatch before Phase 7 on {sid}")
        raw_hashes_before[sid] = h
        source_meta[sid] = {
            "source_id": sid,
            "path": str(raw_p.resolve()),
            "frame_count": int(src["probe"]["video"]["decoded_nb_frames"]),
            "fps_rational": str(src["probe"]["video"]["r_frame_rate"]),
            "fps_float": float(src["probe"]["video"]["fps_float"]),
            "time_base": str(src["probe"]["video"]["time_base"]),
        }

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    common_beats, path_a, path_b, decisions = build_dual_path_proposals(
        segments_hardened=segments_hard,
        fusion_doc=fusion_doc,
        rankings_doc=rankings_doc,
        conflicts=conflicts,
        source_meta=source_meta,
        standard=standard,
        cfg=cfg,
    )

    # Validate BOTH paths against all 12 adversarial invariants!
    req_comp = {"C1517", "C1531", "C1532"}
    val_a = validate_edit_proposal(beats=path_a, source_meta=source_meta, conflicts=conflicts, required_complementary_sources=req_comp)
    val_b = validate_edit_proposal(beats=path_b, source_meta=source_meta, conflicts=conflicts, required_complementary_sources=req_comp)
    if val_a or val_b:
        raise RuntimeError(f"Phase 7 proposal validation failed! path_a={val_a} path_b={val_b}")

    # Attach verified Phase 5 audio & frame evidence links for workbench preview.
    ev_by_take = {x["take_id"]: x for x in p5_ev_idx}
    ev_by_src_default = {
        "C1517": ev_by_take.get("TAKE_C1517_01"),
        "C1531": ev_by_take.get("TAKE_C1531_02"),
        "C1532": ev_by_take.get("TAKE_C1532_03"),
        "C1534": ev_by_take.get("TAKE_C1534_08"),
    }
    tech_beats_all: list[dict[str, Any]] = []
    evidence_index: list[dict[str, Any]] = []
    seen_ev_ids: set[str] = set()
    p5_dir = _p(inp["phase5_dir"])

    for b in [*common_beats, path_a[-1], path_b[-1]]:
        sid = b["source_id"]
        if b["beat_id"] == "BP_07":
            ref = ev_by_take.get("TAKE_C1532_03")
        elif b["beat_id"] == "BP_08A":
            ref = ev_by_take.get("TAKE_C1532_04")
        elif b["beat_id"] == "BP_08B":
            ref = ev_by_take.get("TAKE_C1534_08")
        else:
            ref = ev_by_src_default.get(sid)
        if ref:
            b_aud_rel = _rel_posix(p5_dir / ref["audio_rel"], out_dir)
            b_frm_rel = _rel_posix(p5_dir / ref["frame_rel"], out_dir)
            if ref["take_id"] not in seen_ev_ids:
                seen_ev_ids.add(ref["take_id"])
                evidence_index.append({"evidence_id": ref["take_id"], "source_id": sid, "audio_rel": b_aud_rel, "frame_rel": b_frm_rel})
        else:
            b_aud_rel = b_frm_rel = None

        tech_beats_all.append(
            {
                "beat_id": b["beat_id"],
                "role": b["role"],
                "source_id": sid,
                "primary_concept": b["primary_concept"],
                "alternate_concept": b["alternate_concept"],
                "technique": b["technique"],
                "material": b["material"],
                "typography": b["typography"],
                "animation_curve": b["animation_curve"],
                "audio_cue": b["audio_cue"],
                "applicable_rule_ids": b["applicable_rule_ids"],
                "shin_constraint_flags": b["shin_constraint_flags"],
                "evidence_audio_rel": b_aud_rel,
                "evidence_frame_rel": b_frm_rel,
                "applied": False,
            }
        )

    # Real OpenTimelineIO draft generation & round-trip!
    otio_a = build_and_verify_otio_draft(
        timeline_name="MEHTAR_SHIN_PATH_A_C1532_DRAFT",
        beats=path_a,
        source_meta=source_meta,
        out_otio_path=out_dir / "timeline_path_a_c1532.otio",
    )
    otio_b = build_and_verify_otio_draft(
        timeline_name="MEHTAR_SHIN_PATH_B_C1534_DRAFT",
        beats=path_b,
        source_meta=source_meta,
        out_otio_path=out_dir / "timeline_path_b_c1534.otio",
    )

    wall_sec = round(time.perf_counter() - t_wall0, 4)
    cpu_sec = round(time.process_time() - t_cpu0, 4)
    peak_rss = _peak_rss_mb()

    # Post-run SHA256 check on raw rushes.
    for src in manifest["sources"]:
        sid = src["source_id"]
        if sha256_file(Path(src["path"])) != raw_hashes_before[sid]:
            raise RuntimeError(f"Raw rush mutated during Phase 7: {sid}")

    policy_block = {
        "execution_mode": "CPU_ONLY",
        "allow_paid_apis": False,
        "allow_external_upload": False,
        "allow_gemini_as_reference": False,
        "apply_edits_or_cuts": False,
        "render_video": False,
        "auto_select_final_take": False,
        "apply_effects_in_nle": False,
        "shin_eye_tracker": False,
        "shin_3d_camera_tracker": False,
        "shin_arrows": False,
        "raw_sources_unchanged": True,
    }

    proposals_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE7_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "standard_release_id": standard["release_id"],
        "standard_rule_count_loaded": standard["rule_count"],
        "policy": policy_block,
        "applied": False,
        "final_take_selected": None,
        "decomposition_basis": "Natural sub-beat split derived strictly from real Phase 2.1 hardened segments (3 C1517 + 3 C1531 + 1 C1532 CTA + 1 independent closing beat per A/B path).",
        "paths": {
            "PATH_A_C1532": {"beat_count": len(path_a), "validation_violations": val_a, "beats": path_a},
            "PATH_B_C1534": {"beat_count": len(path_b), "validation_violations": val_b, "beats": path_b},
        },
        "parallel_alternative_closing_note": "TAKE_C1532_07 (C1532_SEG007+008, f589–727, «صحنت کمه», لبخند گرم‌تر در f0658) به‌عنوان گزینهٔ موازی داخل BP_08A و decision_register حفظ شده است.",
    }
    technique_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE7_VERSION,
        "standard_release_id": standard["release_id"],
        "policy": policy_block,
        "applied": False,
        "note": "Dual concepts per beat (Concept A: Mehtar familiar pastel glass, Concept B: fresh restrained alternative). Proposals only; zero effects executed.",
        "beats": tech_beats_all,
    }
    decision_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE7_VERSION,
        "policy": policy_block,
        "decisions_count": len(decisions),
        "decisions": decisions,
    }
    otio_reports = {"PATH_A_C1532": otio_a, "PATH_B_C1534": otio_b}
    benchmark_doc = {
        "schema_version": "1.0.0",
        "engine_version": PHASE7_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "CPU_ONLY",
        "standard_release_id": standard["release_id"],
        "standard_rule_count": standard["rule_count"],
        "policy": policy_block,
        "host_profile": collect_host_profile(),
        "packages": {"opentimelineio": _pkg_version("opentimelineio"), "PyYAML": _pkg_version("PyYAML"), "jsonschema": _pkg_version("jsonschema")},
        "wall_sec": wall_sec,
        "cpu_sec": cpu_sec,
        "peak_rss_mb": peak_rss,
        "path_a_beats": len(path_a),
        "path_b_beats": len(path_b),
        "decisions_count": len(decisions),
        "otio_status": {"path_a": otio_a["status"], "path_b": otio_b["status"]},
        "not_assessed_metrics": {
            "final_render_qc": "NOT_ASSESSED",
            "aesthetic_score_mehtar_100": "NOT_ASSESSED",
            "audio_aesthetic_review_MHT_10_06": "NOT_ASSESSED",
            "lip_sync_feasibility": "NOT_ASSESSED",
            "music_sync_MHT_10_05": "NOT_ASSESSED_MISSING_USER_MUSIC",
            "4k_color_superwhite_recovery": "NOT_ASSESSED_MISSING_4K_ORIGINALS",
            "human_choice_approval": "NOT_ASSESSED",
        },
    }

    (out_dir / "edit_proposals.json").write_text(json.dumps(proposals_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "technique_map.json").write_text(json.dumps(technique_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "decision_register.json").write_text(json.dumps(decision_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "otio_roundtrip_report.json").write_text(json.dumps(otio_reports, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "evidence_index.json").write_text(json.dumps(evidence_index, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "benchmark.json").write_text(json.dumps(benchmark_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Blank human choice CSV.
    review_rows = [
        {"beat_id": b["beat_id"], "path": b["path"], "source_id": b["source_id"], "start_frame": b["start_frame"], "end_frame_exclusive": b["end_frame_exclusive"], "role": b["role"]}
        for b in [*common_beats, path_a[-1], path_b[-1]]
    ]
    csv_path = out_dir / "human_choice_review.csv"
    cols = ["beat_id", "path", "source_id", "start_frame", "end_frame_exclusive", "role", "human_concept_choice", "human_take_choice", "human_cut_approval", "notes"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as cfh:
        w = csv.DictWriter(cfh, fieldnames=cols)
        w.writeheader()
        for r in review_rows:
            w.writerow({**r, "human_concept_choice": "", "human_take_choice": "", "human_cut_approval": "", "notes": ""})

    wb_path = out_dir / "review_edit_workbench.html"
    build_edit_workbench_html(
        proposals_doc=proposals_doc,
        technique_doc=technique_doc,
        decisions=decisions,
        otio_reports=otio_reports,
        benchmark_doc=benchmark_doc,
        review_rows=review_rows,
        out_path=wb_path,
    )

    wb_text = wb_path.read_text(encoding="utf-8")
    if re.search(r"https?://", wb_text, re.IGNORECASE):
        raise RuntimeError("External URL found in Phase 7 offline HTML workbench.")
    for ev_it in evidence_index:
        for k in ("audio_rel", "frame_rel"):
            if ev_it.get(k) and not (out_dir / ev_it[k]).exists():
                raise RuntimeError(f"Broken relative evidence link in Phase 7: {ev_it[k]}")

    return {
        "status": "COMPLETE",
        "engine_version": PHASE7_VERSION,
        "standard_release_id": standard["release_id"],
        "standard_rule_count": standard["rule_count"],
        "path_a_beats": len(path_a),
        "path_b_beats": len(path_b),
        "decisions_count": len(decisions),
        "otio_path_a": otio_a["status"],
        "otio_path_b": otio_b["status"],
        "wall_sec": wall_sec,
        "peak_rss_mb": peak_rss,
        "applied": False,
        "render_executed": False,
        "out_dir": str(out_dir),
    }
