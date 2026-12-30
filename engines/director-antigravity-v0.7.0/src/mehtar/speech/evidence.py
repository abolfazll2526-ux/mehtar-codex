"""Extract real WAV audio snippets and matching PNG frames for Phase 2 speech events."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path


def extract_wav_snippet(
    src_wav: Path,
    out_wav: Path,
    start_sec: float,
    end_sec: float,
    pad_ms: float = 250.0,
) -> dict:
    """Slice exact PCM sample range from 16kHz mono WAV without re-encoding."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    pad_sec = max(0.0, pad_ms / 1000.0)
    with wave.open(str(src_wav), "rb") as wf:
        params = wf.getparams()
        sr = params.framerate
        total_frames = wf.getnframes()
        s_idx = max(0, int(round((start_sec - pad_sec) * sr)))
        e_idx = min(total_frames, int(round((end_sec + pad_sec) * sr)))
        if e_idx <= s_idx:
            e_idx = min(total_frames, s_idx + max(1, int(0.05 * sr)))
        wf.setpos(s_idx)
        frames = wf.readframes(e_idx - s_idx)

    with wave.open(str(out_wav), "wb") as out_wf:
        out_wf.setparams(params)
        out_wf.writeframes(frames)

    return {
        "audio_evidence_path": str(out_wav.resolve()),
        "snippet_start_sec": round(s_idx / sr, 6),
        "snippet_end_sec": round(e_idx / sr, 6),
        "size_bytes": out_wav.stat().st_size,
    }


def extract_frame_png(source_video: Path, out_png: Path, frame_index: int) -> str:
    """Extract exact video frame PNG corresponding to a speech event."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_video),
        "-vf",
        f"select=eq(n\\,{max(0, frame_index)})",
        "-vframes",
        "1",
        "-fps_mode",
        "passthrough",
        str(out_png),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    if res.returncode != 0 or not out_png.exists():
        raise RuntimeError(
            f"Failed to extract frame {frame_index} from {source_video.name}: {res.stderr.strip()}"
        )
    return str(out_png.resolve())
