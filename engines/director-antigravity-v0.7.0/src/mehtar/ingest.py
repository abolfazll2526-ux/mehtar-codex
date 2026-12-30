"""Phase 1 Media Ingest & Timebase pipeline."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __phase_status__, __version__
from .audio_extract import extract_analysis_audio
from .av_sync import evaluate_av_sync
from .benchmark import collect_host_profile, measure_stage, read_self_and_children_peak_rss_mb
from .config import MehtarConfig
from .hashing import sha256_file
from .media_probe import probe_media, write_frame_map_jsonl
from .proxy import build_analysis_proxy, extract_evidence_snapshots
from .schema_validate import assert_valid_document

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".mxf", ".avi", ".webm"}


def derive_source_id(path: Path, role: str) -> str:
    stem = path.stem
    m = re.match(r"^(C\d{4})", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    if role == "reference_edit":
        return f"REF_{re.sub(r'[^A-Za-z0-9]+', '_', stem).strip('_').upper()[:24]}"
    return re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_").upper()[:32] or "SOURCE"


def _discover_videos(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _ingest_single_media(
    path: Path,
    role: str,
    out_dir: Path,
    cfg: MehtarConfig,
    stages: list[dict[str, Any]],
) -> dict[str, Any]:
    source_id = derive_source_id(path, role)
    frame_map_path = out_dir / "frame_maps" / f"{source_id}.frames.jsonl"
    proxy_path = out_dir / "proxies" / f"{source_id}.proxy.mp4"
    audio_path = out_dir / "audio_16k" / f"{source_id}.16k.mono.wav"
    evidence_dir = out_dir / "evidence" / source_id

    with measure_stage(f"hash_before:{source_id}") as m_hash:
        sha_before = sha256_file(path)
        size_bytes = path.stat().st_size
    stages.append(m_hash.to_dict())

    with measure_stage(f"probe:{source_id}") as m_probe:
        probe, frames = probe_media(path, decode_frames=True)
        write_frame_map_jsonl(frames, frame_map_path)
        m_probe.metadata = {"decoded_frames": len(frames), "is_vfr": probe["vfr"]["is_vfr"]}
    stages.append(m_probe.to_dict())

    av_sync = evaluate_av_sync(
        probe,
        warn_offset_ms=cfg.av_sync_warn_ms,
        fail_offset_ms=cfg.av_sync_fail_ms,
    )

    proxy_info: dict[str, Any] | None = None
    if cfg.proxy_enabled and role != "reference_edit":
        with measure_stage(f"proxy:{source_id}") as m_proxy:
            proxy_info = build_analysis_proxy(
                source_path=path,
                proxy_path=proxy_path,
                source_probe=probe,
                source_frames=frames,
                max_width=cfg.proxy_width,
                max_height=cfg.proxy_height,
                crf=cfg.proxy_crf,
                preset=cfg.proxy_preset,
                gop=cfg.proxy_gop,
                pts_tolerance_ms=cfg.pts_tolerance_ms,
            )
            m_proxy.metadata = {
                "proxy_size_bytes": proxy_info["size_bytes"],
                "mapping_passed": proxy_info["mapping_validation"]["passed"],
                "max_pts_err_ms": proxy_info["mapping_validation"]["max_abs_pts_error_ms"],
            }
        stages.append(m_proxy.to_dict())

    audio_info: dict[str, Any] | None = None
    if cfg.raw.get("ingest", {}).get("audio", {}).get("enabled", True):
        with measure_stage(f"audio_16k:{source_id}") as m_audio:
            audio_info = extract_analysis_audio(
                source_path=path,
                audio_out_path=audio_path,
                source_probe=probe,
                sample_rate=cfg.audio_sample_rate,
                channels=cfg.audio_channels,
            )
            if audio_info:
                m_audio.metadata = {
                    "size_bytes": audio_info["size_bytes"],
                    "duration_delta_ms": audio_info["source_duration_delta_ms"],
                }
        stages.append(m_audio.to_dict())

    evidence_images: list[str] = []
    if cfg.extract_evidence_frames and frames:
        positions = tuple(
            cfg.raw.get("ingest", {}).get("evidence", {}).get("snapshot_positions", ["start", "middle", "end"])
        )
        with measure_stage(f"evidence:{source_id}") as m_ev:
            evidence_images = extract_evidence_snapshots(
                source_path=path,
                evidence_dir=evidence_dir,
                source_id=source_id,
                frame_count=len(frames),
                positions=positions,
            )
            m_ev.metadata = {"image_count": len(evidence_images)}
        stages.append(m_ev.to_dict())

    sha_after = sha256_file(path)
    source_unchanged = sha_before == sha_after

    status = "OK"
    if not source_unchanged:
        status = "FAILED"
    elif proxy_info is not None and not proxy_info["mapping_validation"]["passed"]:
        status = "FAILED"
    elif (
        probe["vfr"]["warnings"]
        or probe["crosscheck_warnings"]
        or av_sync["warnings"]
    ):
        status = "WARNING"

    return {
        "source_id": source_id,
        "role": role,
        "path": str(path.resolve()),
        "filename": path.name,
        "size_bytes": size_bytes,
        "sha256": sha_before,
        "sha256_after_ingest": sha_after,
        "source_unchanged": source_unchanged,
        "probe": probe,
        "vfr": probe["vfr"],
        "av_sync": av_sync,
        "frame_map_path": str(frame_map_path.resolve()),
        "proxy": proxy_info,
        "audio_16k": audio_info,
        "evidence_images": evidence_images,
        "status": status,
    }


def run_ingest(
    raw_dir: Path,
    out_dir: Path,
    cfg: MehtarConfig,
    reference_dir: Path | None = None,
    schemas_dir: Path | None = None,
    raw_role: str = "raw_rush_proxy",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Phase 1 ingest over all media files in raw_dir (and optional reference_dir)."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw input directory does not exist: {raw_dir}")

    raw_files = _discover_videos(raw_dir)
    if not raw_files:
        raise FileNotFoundError(f"No supported video files found in {raw_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    stages: list[dict[str, Any]] = []
    host_profile = collect_host_profile()

    sources: list[dict[str, Any]] = []
    for path in raw_files:
        sources.append(_ingest_single_media(path, raw_role, out_dir, cfg, stages))

    reference_assets: list[dict[str, Any]] = []
    if reference_dir is not None and reference_dir.exists():
        for path in _discover_videos(reference_dir):
            reference_assets.append(
                _ingest_single_media(path, "reference_edit", out_dir, cfg, stages)
            )

    deferred_cfg = cfg.raw.get("deferred_artifacts") or {}
    deferred_list = [
        {
            "drive_id": item.get("drive_id"),
            "name": item.get("name", key),
            "status": item.get("status", "DEFERRED"),
            "reason": item.get("reason", ""),
        }
        for key, item in deferred_cfg.items()
    ]

    phase_status = dict(__phase_status__)
    phase_status["phase_0_environment_audit"] = "COMPLETE"
    all_ok = all(entry["status"] in ("OK", "WARNING") and entry["source_unchanged"] for entry in sources)
    phase_status["phase_1_media_ingest_timebase"] = "COMPLETE" if all_ok else "FAILED"

    now_utc = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema_version": "1.0.0",
        "engine_version": __version__,
        "generated_at_utc": now_utc,
        "config_sha256": sha256_file(cfg.source_path),
        "host_profile": host_profile,
        "phase_status": phase_status,
        "sources": sources,
        "reference_assets": reference_assets,
        "deferred_artifacts": deferred_list,
    }

    total_wall = round(sum(s["wall_sec"] for s in stages), 4)
    rss = read_self_and_children_peak_rss_mb()
    benchmarks = {
        "schema_version": "1.0.0",
        "generated_at_utc": now_utc,
        "command": "mehtar ingest",
        "host_profile": host_profile,
        "stages": stages,
        "totals": {
            "total_wall_sec": total_wall,
            "combined_max_rss_mb": rss["combined_max_rss_mb"],
            "self_peak_rss_mb": rss["self_peak_rss_mb"],
            "children_peak_rss_mb": rss["children_peak_rss_mb"],
        },
    }

    if schemas_dir is not None:
        assert_valid_document(manifest, schemas_dir / "manifest.schema.json")
        assert_valid_document(benchmarks, schemas_dir / "benchmarks.schema.json")

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "benchmarks.json").write_text(
        json.dumps(benchmarks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest, benchmarks
