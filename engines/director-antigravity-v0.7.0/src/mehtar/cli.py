"""Command-line interface for Mehtar Rush Intelligence Engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from . import __phase_status__, __version__
from .benchmark import collect_host_profile
from .config import load_config
from .schema_validate import assert_valid_document


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _not_assessed_response(command: str, phase: str, reason: str) -> int:
    payload = {
        "status": "NOT_ASSESSED",
        "command": command,
        "phase": phase,
        "engine_version": __version__,
        "reason": reason,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 2


def _cmd_audit(args: argparse.Namespace) -> int:
    root = _repo_root()
    registry_path = Path(args.registry) if args.registry else root / "config" / "tool_registry.yaml"
    if not registry_path.exists():
        print(json.dumps({"status": "ERROR", "reason": f"Registry not found: {registry_path}"}, ensure_ascii=False))
        return 1
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    report = {
        "schema_version": "1.0.0",
        "engine_version": __version__,
        "host_profile": collect_host_profile(),
        "phase_status": __phase_status__,
        "tool_registry_path": str(registry_path.resolve()),
        "tool_count": len(registry.get("tools", [])),
        "tools": registry.get("tools", []),
    }
    schemas_dir = root / "schemas"
    if (schemas_dir / "phase0_audit.schema.json").exists():
        assert_valid_document(report, schemas_dir / "phase0_audit.schema.json")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest import run_ingest
    from .reporting import render_phase0_1_report_fa

    root = _repo_root()
    cfg_path = Path(args.config) if args.config else root / "config" / "default.yaml"
    cfg = load_config(cfg_path)
    raw_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    ref_dir = Path(args.reference_dir) if args.reference_dir else None
    schemas_dir = root / "schemas"

    try:
        manifest, benchmarks = run_ingest(
            raw_dir=raw_dir,
            out_dir=out_dir,
            cfg=cfg,
            reference_dir=ref_dir,
            schemas_dir=schemas_dir,
            raw_role=args.role,
        )
    except Exception as exc:
        print(
            json.dumps(
                {"status": "FAILED", "command": "mehtar ingest", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    if args.write_report:
        report_md = render_phase0_1_report_fa(
            manifest=manifest,
            benchmarks=benchmarks,
            tool_registry_path=root / "config" / "tool_registry.yaml",
        )
        (out_dir / "report.fa.md").write_text(report_md, encoding="utf-8")

    summary = {
        "status": manifest["phase_status"]["phase_1_media_ingest_timebase"],
        "sources_count": len(manifest["sources"]),
        "reference_count": len(manifest["reference_assets"]),
        "manifest_path": str((out_dir / "manifest.json").resolve()),
        "benchmarks_path": str((out_dir / "benchmarks.json").resolve()),
        "total_wall_sec": benchmarks["totals"]["total_wall_sec"],
        "combined_max_rss_mb": benchmarks["totals"]["combined_max_rss_mb"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "COMPLETE" else 1


def _cmd_speech(args: argparse.Namespace) -> int:
    from .speech.pipeline import run_phase2_speech_pipeline

    root = _repo_root()
    manifest_path = Path(args.manifest)
    cfg_path = Path(args.config) if args.config else root / "config" / "phase2_speech.yaml"
    out_dir = Path(args.out_dir)
    schemas_dir = root / "schemas"
    try:
        bench = run_phase2_speech_pipeline(
            manifest_path=manifest_path,
            config_path=cfg_path,
            out_dir=out_dir,
            schemas_dir=schemas_dir,
            step=args.step,
        )
    except Exception as exc:
        print(
            json.dumps(
                {"status": "FAILED", "command": "mehtar speech", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1
    if args.step in {"vad", "small", "medium_full", "medium_vad_align"}:
        print(json.dumps(bench, ensure_ascii=False, indent=2))
        return 0
    summary = {
        "status": "COMPLETE",
        "selected_export_model": bench["selected_export_model"],
        "alignment_loaded": bench["alignment_model"]["loaded"],
        "total_audio_duration_sec": bench["total_audio_duration_sec"],
        "evidence_count": bench["evidence_count"],
        "out_dir": str(out_dir.resolve()),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_speech_harden(args: argparse.Namespace) -> int:
    from .speech.phase2_1_pipeline import run_phase2_1_pipeline

    root = _repo_root()
    try:
        res = run_phase2_1_pipeline(
            manifest_path=Path(args.manifest),
            phase2_cache_dir=Path(args.phase2_cache),
            config_path=Path(args.config) if args.config else root / "config" / "phase2_1.yaml",
            glossary_path=Path(args.glossary) if args.glossary else root / "config" / "glossary_fa.yaml",
            out_dir=Path(args.out_dir),
            step=args.step,
        )
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "command": "mehtar speech-harden", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_evaluate_speech(args: argparse.Namespace) -> int:
    from .speech.evaluator import evaluate_against_human_csv

    try:
        res = evaluate_against_human_csv(
            review_csv_path=Path(args.review_csv),
            target_median_ms=float(args.target_median_ms),
            target_p95_ms=float(args.target_p95_ms),
        )
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "command": "mehtar evaluate-speech", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_vision(args: argparse.Namespace) -> int:
    from .vision.pipeline import run_phase3_vision_pipeline

    root = _repo_root()
    try:
        res = run_phase3_vision_pipeline(
            manifest_path=Path(args.manifest),
            config_path=Path(args.config) if args.config else root / "config" / "phase3_vision.yaml",
            out_dir=Path(args.out_dir),
            repo_root=root,
        )
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "command": "mehtar vision", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_evaluate_vision(args: argparse.Namespace) -> int:
    from .vision.evaluator import evaluate_vision_human_csv

    try:
        res = evaluate_vision_human_csv(Path(args.review_csv))
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "command": "mehtar evaluate-vision", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_prosody(args: argparse.Namespace) -> int:
    from .prosody.pipeline import run_phase4_prosody_pipeline

    root = _repo_root()
    try:
        res = run_phase4_prosody_pipeline(
            manifest_path=Path(args.manifest),
            config_path=Path(args.config) if args.config else root / "config" / "phase4_prosody.yaml",
            out_dir=Path(args.out_dir),
            repo_root=root,
        )
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "command": "mehtar prosody", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_evaluate_prosody(args: argparse.Namespace) -> int:
    from .prosody.evaluator import evaluate_prosody_human_csv

    try:
        res = evaluate_prosody_human_csv(Path(args.review_csv))
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "command": "mehtar evaluate-prosody", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_takes(args: argparse.Namespace) -> int:
    from .takes.pipeline import run_phase5_takes_pipeline

    root = _repo_root()
    try:
        res = run_phase5_takes_pipeline(
            config_path=Path(args.config) if args.config else root / "config" / "phase5_takes.yaml",
            out_dir=Path(args.out_dir),
            repo_root=root,
        )
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "command": "mehtar takes", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_evaluate_takes(args: argparse.Namespace) -> int:
    from .takes.evaluator import evaluate_takes_human_csv

    try:
        res = evaluate_takes_human_csv(Path(args.review_csv))
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "command": "mehtar evaluate-takes", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_fusion(args: argparse.Namespace) -> int:
    from .fusion.pipeline import run_phase6_fusion_pipeline

    root = _repo_root()
    try:
        res = run_phase6_fusion_pipeline(
            config_path=Path(args.config) if args.config else root / "config" / "phase6_fusion.yaml",
            out_dir=Path(args.out_dir),
            repo_root=root,
        )
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "command": "mehtar fusion", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_evaluate_fusion(args: argparse.Namespace) -> int:
    from .fusion.evaluator import evaluate_fusion_human_csv

    try:
        res = evaluate_fusion_human_csv(Path(args.review_csv))
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "command": "mehtar evaluate-fusion", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_proposals(args: argparse.Namespace) -> int:
    from .proposals.pipeline import run_phase7_proposals_pipeline

    root = _repo_root()
    try:
        res = run_phase7_proposals_pipeline(
            config_path=Path(args.config) if args.config else root / "config" / "phase7_proposals.yaml",
            out_dir=Path(args.out_dir),
            repo_root=root,
        )
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "command": "mehtar proposals", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mehtar",
        description="Mehtar Rush Intelligence Engine (CPU-first Persian video rush analyzer)",
    )
    parser.add_argument("--version", action="version", version=f"mehtar {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Phase 0: inspect host capabilities and tool registry.")
    p_audit.add_argument("--registry", help="Path to tool_registry.yaml")
    p_audit.add_argument("--out", help="Optional output path for JSON audit report")
    p_audit.set_defaults(func=_cmd_audit)

    p_ingest = sub.add_parser("ingest", help="Phase 1: hash, probe, verify timebase/VFR, build proxies & 16kHz audio.")
    p_ingest.add_argument("--input-dir", required=True, help="Directory containing raw rush videos")
    p_ingest.add_argument("--reference-dir", help="Optional directory containing client reference edit(s)")
    p_ingest.add_argument("--out-dir", required=True, help="Output directory for manifest, proxies, audio, evidence")
    p_ingest.add_argument("--config", help="Path to YAML config file (defaults to config/default.yaml)")
    p_ingest.add_argument("--role", choices=["raw_rush_proxy", "raw_rush_4k"], default="raw_rush_proxy")
    p_ingest.add_argument("--write-report", action="store_true", help="Write report.fa.md from measured results")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_speech = sub.add_parser("speech", help="Phase 2: Persian ASR, Silero VAD, WhisperX alignment & speech events.")
    p_speech.add_argument("--manifest", required=True, help="Path to Phase 1 manifest.json")
    p_speech.add_argument("--out-dir", required=True, help="Output directory for Phase 2 artifacts")
    p_speech.add_argument("--config", help="Path to Phase 2 YAML config (defaults to config/phase2_speech.yaml)")
    p_speech.add_argument(
        "--step",
        choices=["all", "vad", "small", "medium_full", "medium_vad_align", "export"],
        default="all",
        help="Checkpointed execution step for resumable CPU runs",
    )
    p_speech.set_defaults(func=_cmd_speech)

    p_hard = sub.add_parser("speech-harden", help="Phase 2.1: Large-v3 INT8 pilot/full, 3-way diff, local alignment, HTML workbench.")
    p_hard.add_argument("--manifest", required=True, help="Path to Phase 1 manifest.json")
    p_hard.add_argument("--phase2-cache", required=True, help="Path to workspace/phase2/_cache")
    p_hard.add_argument("--out-dir", required=True, help="Output directory for Phase 2.1 artifacts")
    p_hard.add_argument("--config", help="Path to Phase 2.1 YAML config")
    p_hard.add_argument("--glossary", help="Path to Persian brand glossary YAML")
    p_hard.add_argument("--step", choices=["large_pilot", "large_rest", "build"], default="build")
    p_hard.set_defaults(func=_cmd_speech_harden)

    p_evsp = sub.add_parser("evaluate-speech", help="Evaluate ASR outputs against completed human ground_truth_review.csv.")
    p_evsp.add_argument("--review-csv", required=True, help="Path to ground_truth_review.csv")
    p_evsp.add_argument("--target-median-ms", type=float, default=80.0)
    p_evsp.add_argument("--target-p95-ms", type=float, default=200.0)
    p_evsp.set_defaults(func=_cmd_evaluate_speech)

    p_vis = sub.add_parser("vision", help="Phase 3: observational Performance Vision (MediaPipe + OpenCV RANSAC).")
    p_vis.add_argument("--manifest", required=True, help="Path to Phase 1 manifest.json")
    p_vis.add_argument("--out-dir", required=True, help="Output directory for Phase 3 artifacts")
    p_vis.add_argument("--config", help="Path to Phase 3 YAML config")
    p_vis.set_defaults(func=_cmd_vision)

    p_evv = sub.add_parser("evaluate-vision", help="Evaluate Phase 3 vision events against human CSV.")
    p_evv.add_argument("--review-csv", required=True, help="Path to vision_ground_truth_review.csv")
    p_evv.set_defaults(func=_cmd_evaluate_vision)

    p_pro = sub.add_parser("prosody", help="Phase 4: CPU acoustic Speech Rhythm & Prosody analysis (no ASR text, no cuts).")
    p_pro.add_argument("--manifest", required=True, help="Path to Phase 1 manifest.json")
    p_pro.add_argument("--out-dir", required=True, help="Output directory for Phase 4 artifacts")
    p_pro.add_argument("--config", help="Path to Phase 4 YAML config (defaults to config/phase4_prosody.yaml)")
    p_pro.set_defaults(func=_cmd_prosody)

    p_evp = sub.add_parser("evaluate-prosody", help="Evaluate Phase 4 prosody events against human CSV.")
    p_evp.add_argument("--review-csv", required=True, help="Path to prosody_ground_truth_review.csv")
    p_evp.set_defaults(func=_cmd_evaluate_prosody)

    p_takes = sub.add_parser("takes", help="Phase 5: CPU take comparison intelligence (UNCALIBRATED, applied=false).")
    p_takes.add_argument("--out-dir", required=True, help="Output directory for Phase 5 artifacts")
    p_takes.add_argument("--config", help="Path to Phase 5 YAML config (defaults to config/phase5_takes.yaml)")
    p_takes.set_defaults(func=_cmd_takes)

    p_evt = sub.add_parser("evaluate-takes", help="Evaluate Phase 5 take comparison against human CSV.")
    p_evt.add_argument("--review-csv", required=True, help="Path to ground_truth_review.csv")
    p_evt.set_defaults(func=_cmd_evaluate_takes)

    p_fus = sub.add_parser("fusion", help="Phase 6: CPU multimodal evidence fusion (no cuts, no OTIO, applied=false).")
    p_fus.add_argument("--out-dir", required=True, help="Output directory for Phase 6 artifacts")
    p_fus.add_argument("--config", help="Path to Phase 6 YAML config (defaults to config/phase6_fusion.yaml)")
    p_fus.set_defaults(func=_cmd_fusion)

    p_evf = sub.add_parser("evaluate-fusion", help="Evaluate Phase 6 multimodal fusion against human CSV.")
    p_evf.add_argument("--review-csv", required=True, help="Path to ground_truth_review.csv")
    p_evf.set_defaults(func=_cmd_evaluate_fusion)

    p_prop = sub.add_parser("proposals", help="Phase 7: evidence-grounded edit proposals & draft OTIO (applied=false, no render).")
    p_prop.add_argument("--out-dir", required=True, help="Output directory for Phase 7 artifacts")
    p_prop.add_argument("--config", help="Path to Phase 7 YAML config (defaults to config/phase7_proposals.yaml)")
    p_prop.set_defaults(func=_cmd_proposals)

    p_analyze = sub.add_parser("analyze", help="Phases 2-4: speech, vision, and prosody analysis (NOT_ASSESSED yet).")
    p_analyze.set_defaults(
        func=lambda _a: _not_assessed_response(
            "mehtar analyze",
            "phases_2_to_4",
            "Phases 2 (Persian Speech), 3 (Performance Vision), and 4 (Prosody) are pending approval & CPU benchmarking.",
        )
    )

    p_cmp = sub.add_parser("compare-takes", help="Phase 5: duplicate take clustering & ranking (NOT_ASSESSED yet).")
    p_cmp.set_defaults(
        func=lambda _a: _not_assessed_response(
            "mehtar compare-takes",
            "phase_5_take_intelligence",
            "Phase 5 depends on Phase 2/3/4 measured outputs.",
        )
    )

    p_cuts = sub.add_parser("propose-cuts", help="Phase 6: multimodal cut proposals (NOT_ASSESSED yet).")
    p_cuts.set_defaults(
        func=lambda _a: _not_assessed_response(
            "mehtar propose-cuts",
            "phase_6_multimodal_fusion",
            "Phase 6 depends on Phases 2-5 measured outputs.",
        )
    )

    p_exp = sub.add_parser("export", help="Phase 7: export timeline.otio, SRT, and editorial bundle (NOT_ASSESSED yet).")
    p_exp.set_defaults(
        func=lambda _a: _not_assessed_response(
            "mehtar export",
            "phase_7_full_cli_exports",
            "Full OTIO/SRT export activates once Phases 2-6 produce verified segments and cuts.",
        )
    )

    p_eval = sub.add_parser("evaluate", help="Phase 8: benchmark against human reference and Gemini report (NOT_ASSESSED yet).")
    p_eval.set_defaults(
        func=lambda _a: _not_assessed_response(
            "mehtar evaluate",
            "phase_8_shin_benchmark",
            "Phase 8 evaluation and Gemini comparison are deferred until after independent Phase 2-6 analysis.",
        )
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
