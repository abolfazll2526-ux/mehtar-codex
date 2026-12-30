"""A/V sync inspection based on stream start PTS, duration delta, and container checks."""

from __future__ import annotations

from typing import Any

from .timebase import parse_rational


def evaluate_av_sync(
    probe: dict[str, Any],
    warn_offset_ms: float = 40.0,
    fail_offset_ms: float = 120.0,
) -> dict[str, Any]:
    """Compare video and audio start times and durations without fabricating lip-sync claims.

    NOTE: Container/PTS alignment checks stream timing accuracy only. Semantic/acoustic
    lip-sync verification requires Phase 2 (speech) + Phase 3 (lip motion).
    """
    video = probe.get("video") or {}
    audio = probe.get("audio")
    if audio is None:
        return {
            "status": "NO_AUDIO",
            "has_audio": False,
            "start_offset_ms": None,
            "duration_delta_ms": None,
            "lip_sync_assessment": "NOT_ASSESSED",
            "warnings": ["AUDIO_STREAM_MISSING"],
        }

    v_start = parse_rational(video.get("start_time_sec"))
    a_start = parse_rational(audio.get("start_time_sec"))
    v_dur = parse_rational(video.get("duration_sec"))
    a_dur = parse_rational(audio.get("duration_sec"))

    start_offset_ms: float | None = None
    duration_delta_ms: float | None = None
    warnings: list[str] = []

    if v_start is not None and a_start is not None:
        start_offset_ms = round(float(a_start - v_start) * 1000.0, 4)
        abs_start = abs(start_offset_ms)
        if abs_start > fail_offset_ms:
            warnings.append(f"AV_START_OFFSET_HIGH:{start_offset_ms:.3f}ms")
        elif abs_start > warn_offset_ms:
            warnings.append(f"AV_START_OFFSET_WARN:{start_offset_ms:.3f}ms")

    if v_dur is not None and a_dur is not None:
        duration_delta_ms = round(float(a_dur - v_dur) * 1000.0, 4)
        abs_dur = abs(duration_delta_ms)
        if abs_dur > fail_offset_ms:
            warnings.append(f"AV_DURATION_DELTA_HIGH:{duration_delta_ms:.3f}ms")
        elif abs_dur > warn_offset_ms:
            warnings.append(f"AV_DURATION_DELTA_WARN:{duration_delta_ms:.3f}ms")

    status = "OK"
    if any("HIGH" in w for w in warnings):
        status = "WARNING_LARGE_OFFSET"
    elif warnings:
        status = "WARNING"

    return {
        "status": status,
        "has_audio": True,
        "video_start_sec": video.get("start_time_sec"),
        "audio_start_sec": audio.get("start_time_sec"),
        "start_offset_ms": start_offset_ms,
        "video_duration_sec": video.get("duration_sec"),
        "audio_duration_sec": audio.get("duration_sec"),
        "duration_delta_ms": duration_delta_ms,
        "warn_offset_ms": warn_offset_ms,
        "fail_offset_ms": fail_offset_ms,
        "method": "container_stream_pts_and_duration_comparison",
        "lip_sync_assessment": "NOT_ASSESSED",
        "warnings": warnings,
    }
