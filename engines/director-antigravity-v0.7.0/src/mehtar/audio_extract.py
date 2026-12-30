"""Analytical mono 16kHz PCM audio extraction preserving source time mapping."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .hashing import sha256_file
from .timebase import parse_rational


def extract_analysis_audio(
    source_path: Path,
    audio_out_path: Path,
    source_probe: dict[str, Any],
    sample_rate: int = 16000,
    channels: int = 1,
) -> dict[str, Any] | None:
    """Extract mono 16kHz PCM WAV (16-bit LE) and verify duration alignment."""
    src_audio = source_probe.get("audio")
    if src_audio is None:
        return None

    audio_out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(audio_out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio extraction failed for {source_path.name}: {res.stderr.strip()}"
        )

    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(audio_out_path),
    ]
    pr = subprocess.run(probe_cmd, capture_output=True, text=True, check=False, timeout=30)
    if pr.returncode != 0:
        raise RuntimeError(f"ffprobe failed on extracted audio {audio_out_path.name}: {pr.stderr.strip()}")
    data = json.loads(pr.stdout)
    astream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}

    src_dur = parse_rational(src_audio.get("duration_sec"))
    out_dur = parse_rational(astream.get("duration") or fmt.get("duration"))
    dur_delta_ms = (
        round(float(out_dur - src_dur) * 1000.0, 4)
        if src_dur is not None and out_dur is not None
        else None
    )

    return {
        "path": str(audio_out_path),
        "filename": audio_out_path.name,
        "size_bytes": audio_out_path.stat().st_size,
        "sha256": sha256_file(audio_out_path),
        "codec": astream.get("codec_name"),
        "sample_rate": int(astream["sample_rate"]) if astream.get("sample_rate") else None,
        "channels": astream.get("channels"),
        "source_audio_start_sec": src_audio.get("start_time_sec"),
        "duration_sec": astream.get("duration") or fmt.get("duration"),
        "source_duration_delta_ms": dur_delta_ms,
        "ffmpeg_cmd": cmd,
    }
