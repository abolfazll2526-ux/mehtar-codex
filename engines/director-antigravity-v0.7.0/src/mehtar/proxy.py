"""Lightweight analysis proxy generation preserving exact duration and frame/PTS mapping."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .hashing import sha256_file
from .media_probe import probe_media
from .timebase import assert_strict_frame_mapping


def _compute_even_fit(src_w: int, src_h: int, max_w: int, max_h: int) -> tuple[int, int]:
    """Compute even width/height fitting within (max_w, max_h) without upscaling."""
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"Invalid source dimensions: {src_w}x{src_h}")
    scale = min(1.0, max_w / src_w, max_h / src_h)
    w = max(2, int(round(src_w * scale / 2.0)) * 2)
    h = max(2, int(round(src_h * scale / 2.0)) * 2)
    return w, h


def build_analysis_proxy(
    source_path: Path,
    proxy_path: Path,
    source_probe: dict[str, Any],
    source_frames: list,
    max_width: int = 540,
    max_height: int = 960,
    crf: int = 28,
    preset: str = "veryfast",
    gop: int = 25,
    pts_tolerance_ms: float = 1.0,
) -> dict[str, Any]:
    """Generate a lightweight CPU analysis proxy with strict passthrough frame timing.

    Uses `-fps_mode passthrough` and `-copyts` / `-start_at_zero` (only when start is
    aligned) so VFR/CFR frame count and relative PTS stay 1:1 with the source rush.
    Never overwrites the source file.
    """
    if source_path.resolve() == proxy_path.resolve():
        raise ValueError("Refusing to write proxy onto the source file path.")

    proxy_path.parent.mkdir(parents=True, exist_ok=True)
    v = source_probe["video"]
    # FFmpeg auto-rotates before scale filter; compute fit against display dims.
    disp_w = int(v["display_width"])
    disp_h = int(v["display_height"])
    target_w, target_h = _compute_even_fit(disp_w, disp_h, max_width, max_height)

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-map",
        "0:v:0",
    ]
    if source_probe.get("audio") is not None:
        cmd.extend(["-map", "0:a:0?"])

    cmd.extend(
        [
            "-vf",
            f"scale={target_w}:{target_h}:flags=lanczos",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-g",
            str(gop),
            "-keyint_min",
            str(gop),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
    )
    if source_probe.get("audio") is not None:
        cmd.extend(["-c:a", "aac", "-b:a", "96k"])
    else:
        cmd.append("-an")

    cmd.append(str(proxy_path))

    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
    if res.returncode != 0:
        raise RuntimeError(
            f"ffmpeg proxy generation failed for {source_path.name}: {res.stderr.strip()}"
        )

    proxy_probe, proxy_frames = probe_media(proxy_path, decode_frames=True)
    mapping = assert_strict_frame_mapping(
        source_frames=source_frames,
        proxy_frames=proxy_frames,
        max_tolerance_ms=pts_tolerance_ms,
    )

    return {
        "path": str(proxy_path),
        "filename": proxy_path.name,
        "size_bytes": proxy_path.stat().st_size,
        "sha256": sha256_file(proxy_path),
        "target_width": target_w,
        "target_height": target_h,
        "actual_width": proxy_probe["video"]["width"],
        "actual_height": proxy_probe["video"]["height"],
        "duration_sec": proxy_probe["video"]["duration_sec"],
        "duration_float": proxy_probe["video"]["duration_float"],
        "decoded_nb_frames": proxy_probe["video"]["decoded_nb_frames"],
        "vfr": proxy_probe["vfr"]["is_vfr"],
        "mapping_validation": mapping,
        "ffmpeg_cmd": cmd,
    }


def extract_evidence_snapshots(
    source_path: Path,
    evidence_dir: Path,
    source_id: str,
    frame_count: int,
    positions: tuple[str, ...] = ("start", "middle", "end"),
) -> list[str]:
    """Extract deterministic PNG frames from source for visual Phase 1 inspection."""
    if frame_count <= 0:
        return []
    evidence_dir.mkdir(parents=True, exist_ok=True)
    index_map = {
        "start": 0,
        "middle": max(0, (frame_count - 1) // 2),
        "end": max(0, frame_count - 1),
    }
    outputs: list[str] = []
    for label in positions:
        fidx = index_map.get(label)
        if fidx is None:
            continue
        out_png = evidence_dir / f"{source_id}_{label}_f{fidx:05d}.png"
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source_path),
            "-vf",
            f"select=eq(n\\,{fidx})",
            "-vframes",
            "1",
            "-fps_mode",
            "passthrough",
            str(out_png),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
        if res.returncode != 0 or not out_png.exists():
            raise RuntimeError(
                f"Failed to extract evidence frame {label} (n={fidx}) for {source_id}: {res.stderr.strip()}"
            )
        outputs.append(str(out_png))
    return outputs
