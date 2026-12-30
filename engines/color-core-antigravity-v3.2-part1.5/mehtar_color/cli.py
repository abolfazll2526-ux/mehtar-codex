"""Command-line interface for MEHTAR Creative Color Intelligence Core v0.1.0."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .color_management.ocio_manager import DEFAULT_ACES_13_CONFIG_URI, OCIOManager
from .core.buffer import ENGINE_NAME, ENGINE_VERSION
from .core.utils import write_json
from .decode_encode.ffmpeg_io import probe_ffmpeg_capabilities, probe_superwhite_paths
from .ingest.profile_audit import audit_media_profile
from .validation_and_evidence.benchmark_and_evidence import (
    build_and_verify_zip,
    generate_evidence_artifacts,
    run_cpu_ram_benchmarks,
)
from .validation_and_evidence.schemas import export_all_schemas


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mehtar-color",
        description=f"{ENGINE_NAME} v{ENGINE_VERSION} — Phase 0, Chapters 1 & 2 CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_env = sub.add_parser("audit-env", help="Audit FFmpeg, libzimg, OCIO config, and environment.")
    p_env.add_argument("--config", default=DEFAULT_ACES_13_CONFIG_URI)

    p_ing = sub.add_parser("audit-media", help="Read-only ffprobe & profile audit for a media file.")
    p_ing.add_argument("media_path")
    p_ing.add_argument("--output", default=None)

    p_sw = sub.add_parser("probe-superwhites", help="Run FFV1 & ProRes 10-bit super-white preservation probe.")
    p_sw.add_argument("--work-dir", default=None)
    p_sw.add_argument("--output", default=None)

    p_sc = sub.add_parser("export-schemas", help="Export JSON schemas to directory.")
    p_sc.add_argument("out_dir")

    p_bm = sub.add_parser("benchmark", help="Run real CPU/RAM benchmarks.")
    p_bm.add_argument("--output", default=None)

    p_ev = sub.add_parser("generate-evidence", help="Generate synthetic before/after visual & numeric evidence.")
    p_ev.add_argument("out_dir")

    p_zip = sub.add_parser("package-zip", help="Create and verify deliverable ZIP with SHA256.")
    p_zip.add_argument("root_dir")
    p_zip.add_argument("zip_path")

    args = parser.parse_args(argv)
    if args.cmd == "audit-env":
        mgr = OCIOManager(args.config)
        out = {
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "ffmpeg": probe_ffmpeg_capabilities(),
            "ocio": mgr.info.to_dict(),
        }
        _print_json(out)
        return 0
    if args.cmd == "audit-media":
        res = audit_media_profile(args.media_path).to_dict()
        if args.output:
            write_json(args.output, res)
        _print_json(res)
        return 0
    if args.cmd == "probe-superwhites":
        res = probe_superwhite_paths(work_dir=args.work_dir)
        if args.output:
            write_json(args.output, res)
        _print_json(res)
        return 0
    if args.cmd == "export-schemas":
        paths = export_all_schemas(args.out_dir)
        _print_json({"exported": paths})
        return 0
    if args.cmd == "benchmark":
        res = run_cpu_ram_benchmarks()
        if args.output:
            write_json(args.output, res)
        _print_json(res)
        return 0
    if args.cmd == "generate-evidence":
        res = generate_evidence_artifacts(args.out_dir)
        _print_json(res)
        return 0
    if args.cmd == "package-zip":
        res = build_and_verify_zip(args.root_dir, args.zip_path)
        _print_json(res)
        return 0 if res["integrity_ok"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
