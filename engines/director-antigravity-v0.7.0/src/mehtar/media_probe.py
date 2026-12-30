"""Dual-backend media probe (PyAV + ffprobe) with exact frame/PTS inspection."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import av

from .timebase import (
    FrameTiming,
    analyze_vfr,
    format_rational,
    fraction_to_float,
    parse_rational,
    pts_to_seconds,
)


def _run_ffprobe_json(path: Path, show_frames: bool = False) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
    ]
    if show_frames:
        cmd.extend(
            [
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=pts,pkt_dts,best_effort_timestamp,pts_time,duration,duration_time,key_frame,pict_type",
            ]
        )
    cmd.append(str(path))
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed (exit {res.returncode}) on {path.name}: {res.stderr.strip()}"
        )
    return json.loads(res.stdout)


def _extract_rotation_deg(stream: dict[str, Any]) -> int:
    """Extract display rotation angle from tags or display matrix side data."""
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(float(tags["rotate"])) % 360
        except ValueError:
            pass
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"]))) % 360
            except (TypeError, ValueError):
                pass
    return 0


def probe_video_frames_pyav(path: Path) -> tuple[list[FrameTiming], dict[str, Any]]:
    """Decode video frame timestamps via PyAV for exact PTS/time_base verification."""
    frames: list[FrameTiming] = []
    meta: dict[str, Any] = {}
    with av.open(str(path)) as container:
        video_streams = [s for s in container.streams if s.type == "video"]
        if not video_streams:
            raise RuntimeError(f"No video stream found in {path.name}")
        vstream = video_streams[0]
        tb = vstream.time_base
        if tb is None:
            raise RuntimeError(f"Missing video time_base in {path.name}")

        meta["pyav_stream_time_base"] = format_rational(tb)
        meta["pyav_average_rate"] = format_rational(vstream.average_rate) if vstream.average_rate else None
        meta["pyav_base_rate"] = format_rational(vstream.base_rate) if vstream.base_rate else None
        meta["pyav_guessed_rate"] = format_rational(vstream.guessed_rate) if vstream.guessed_rate else None
        meta["pyav_codec_name"] = vstream.codec_context.name
        meta["pyav_pix_fmt"] = vstream.codec_context.pix_fmt
        meta["pyav_width"] = vstream.codec_context.width
        meta["pyav_height"] = vstream.codec_context.height
        meta["pyav_start_time"] = vstream.start_time
        meta["pyav_duration_ticks"] = vstream.duration
        meta["pyav_declared_frames"] = vstream.frames
        meta["pyav_color_range"] = str(vstream.codec_context.color_range) if vstream.codec_context.color_range is not None else None
        meta["pyav_colorspace"] = str(vstream.codec_context.colorspace) if vstream.codec_context.colorspace is not None else None
        meta["pyav_color_primaries"] = str(vstream.codec_context.color_primaries) if vstream.codec_context.color_primaries is not None else None
        meta["pyav_color_trc"] = str(vstream.codec_context.color_trc) if vstream.codec_context.color_trc is not None else None

        audio_streams = [s for s in container.streams if s.type == "audio"]
        if audio_streams:
            astream = audio_streams[0]
            meta["pyav_audio_time_base"] = format_rational(astream.time_base) if astream.time_base else None
            meta["pyav_audio_start_time"] = astream.start_time
            meta["pyav_audio_duration_ticks"] = astream.duration
            meta["pyav_audio_codec"] = astream.codec_context.name
            meta["pyav_audio_sample_rate"] = astream.codec_context.sample_rate
            meta["pyav_audio_channels"] = astream.codec_context.channels
        else:
            meta["pyav_audio_codec"] = None

        for idx, frame in enumerate(container.decode(video=0)):
            pts = frame.pts
            dts = frame.dts
            dur = getattr(frame, "duration", None)
            pts_time = pts_to_seconds(pts, tb) if pts is not None else None
            dur_sec = pts_to_seconds(dur, tb) if dur is not None else None
            pict_type = str(frame.pict_type) if frame.pict_type is not None else None
            frames.append(
                FrameTiming(
                    frame_index=idx,
                    pts=pts,
                    dts=dts,
                    duration_ticks=dur,
                    time_base=tb,
                    pts_time=pts_time,
                    duration_sec=dur_sec,
                    is_keyframe=bool(frame.key_frame),
                    pict_type=pict_type,
                )
            )
    meta["pyav_decoded_frame_count"] = len(frames)
    return frames, meta


def probe_media(path: Path, decode_frames: bool = True) -> tuple[dict[str, Any], list[FrameTiming]]:
    """Run full ffprobe + PyAV cross-checked probe on a media file."""
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    ff_data = _run_ffprobe_json(path, show_frames=False)
    fmt = ff_data.get("format") or {}
    streams = ff_data.get("streams") or []

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video_stream is None:
        raise RuntimeError(f"No video stream in media file: {path.name}")

    v_tb = parse_rational(video_stream.get("time_base"))
    r_fps = parse_rational(video_stream.get("r_frame_rate"))
    avg_fps = parse_rational(video_stream.get("avg_frame_rate"))
    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    rotation_deg = _extract_rotation_deg(video_stream)
    if rotation_deg in (90, 270):
        display_width, display_height = height, width
    else:
        display_width, display_height = width, height

    v_start_time_s = parse_rational(video_stream.get("start_time"))
    v_duration_s = parse_rational(video_stream.get("duration"))
    fmt_duration_s = parse_rational(fmt.get("duration"))

    audio_info: dict[str, Any] | None = None
    if audio_stream is not None:
        a_tb = parse_rational(audio_stream.get("time_base"))
        a_start_s = parse_rational(audio_stream.get("start_time"))
        a_dur_s = parse_rational(audio_stream.get("duration"))
        audio_info = {
            "index": audio_stream.get("index"),
            "codec_name": audio_stream.get("codec_name"),
            "codec_long_name": audio_stream.get("codec_long_name"),
            "profile": audio_stream.get("profile"),
            "sample_rate": int(audio_stream["sample_rate"]) if audio_stream.get("sample_rate") else None,
            "channels": audio_stream.get("channels"),
            "channel_layout": audio_stream.get("channel_layout"),
            "sample_fmt": audio_stream.get("sample_fmt"),
            "bit_rate": int(audio_stream["bit_rate"]) if audio_stream.get("bit_rate") else None,
            "time_base": format_rational(a_tb) if a_tb else None,
            "start_pts": audio_stream.get("start_pts"),
            "start_time_sec": format_rational(a_start_s) if a_start_s is not None else None,
            "start_time_float": fraction_to_float(a_start_s),
            "duration_ts": audio_stream.get("duration_ts"),
            "duration_sec": format_rational(a_dur_s) if a_dur_s is not None else None,
            "duration_float": fraction_to_float(a_dur_s),
            "nb_frames": int(audio_stream["nb_frames"]) if str(audio_stream.get("nb_frames", "")).isdigit() else None,
        }

    frames: list[FrameTiming] = []
    pyav_meta: dict[str, Any] = {}
    if decode_frames:
        frames, pyav_meta = probe_video_frames_pyav(path)
        tb_for_vfr = frames[0].time_base if frames else (v_tb or Fraction(1, 1000))
    else:
        tb_for_vfr = v_tb or Fraction(1, 1000)

    vfr_report = analyze_vfr(
        pts_values=[f.pts for f in frames],
        time_base=tb_for_vfr,
        r_frame_rate=r_fps,
        avg_frame_rate=avg_fps,
    )

    # Cross-check frame count declared vs decoded.
    nb_frames_raw = video_stream.get("nb_frames")
    declared_nb_frames = int(nb_frames_raw) if str(nb_frames_raw).isdigit() else None
    cross_checks: list[str] = []
    if decode_frames and declared_nb_frames is not None and len(frames) != declared_nb_frames:
        cross_checks.append(f"FRAME_COUNT_MISMATCH:ffprobe={declared_nb_frames},pyav={len(frames)}")

    # Compute exact stream duration from decoded frame PTS if available.
    measured_video_span_sec: Fraction | None = None
    if len(frames) >= 2 and frames[0].pts_time is not None and frames[-1].pts_time is not None:
        last_dur = frames[-1].duration_sec
        if last_dur is None:
            last_dur = frames[-1].pts_time - frames[-2].pts_time
        measured_video_span_sec = (frames[-1].pts_time - frames[0].pts_time) + last_dur

    probe = {
        "container": {
            "format_name": fmt.get("format_name"),
            "format_long_name": fmt.get("format_long_name"),
            "size_bytes": int(fmt["size"]) if fmt.get("size") else path.stat().st_size,
            "bit_rate": int(fmt["bit_rate"]) if fmt.get("bit_rate") else None,
            "start_time": fmt.get("start_time"),
            "duration_sec": format_rational(fmt_duration_s) if fmt_duration_s is not None else None,
            "duration_float": fraction_to_float(fmt_duration_s),
            "nb_streams": fmt.get("nb_streams"),
            "tags": fmt.get("tags") or {},
        },
        "video": {
            "index": video_stream.get("index"),
            "codec_name": video_stream.get("codec_name"),
            "profile": video_stream.get("profile"),
            "level": video_stream.get("level"),
            "coded_width": video_stream.get("coded_width"),
            "coded_height": video_stream.get("coded_height"),
            "width": width,
            "height": height,
            "display_width": display_width,
            "display_height": display_height,
            "rotation_deg": rotation_deg,
            "sample_aspect_ratio": video_stream.get("sample_aspect_ratio"),
            "display_aspect_ratio": video_stream.get("display_aspect_ratio"),
            "pix_fmt": video_stream.get("pix_fmt"),
            "color_space": video_stream.get("color_space"),
            "color_range": video_stream.get("color_range"),
            "color_transfer": video_stream.get("color_transfer"),
            "color_primaries": video_stream.get("color_primaries"),
            "chroma_location": video_stream.get("chroma_location"),
            "field_order": video_stream.get("field_order"),
            "time_base": format_rational(v_tb) if v_tb else None,
            "r_frame_rate": format_rational(r_fps) if r_fps else None,
            "avg_frame_rate": format_rational(avg_fps) if avg_fps else None,
            "fps_float": round(fraction_to_float(avg_fps), 6) if avg_fps else None,
            "start_pts": video_stream.get("start_pts"),
            "start_time_sec": format_rational(v_start_time_s) if v_start_time_s is not None else None,
            "start_time_float": fraction_to_float(v_start_time_s),
            "duration_ts": video_stream.get("duration_ts"),
            "duration_sec": format_rational(v_duration_s) if v_duration_s is not None else None,
            "duration_float": fraction_to_float(v_duration_s),
            "measured_span_sec": format_rational(measured_video_span_sec) if measured_video_span_sec is not None else None,
            "measured_span_float": fraction_to_float(measured_video_span_sec),
            "declared_nb_frames": declared_nb_frames,
            "decoded_nb_frames": len(frames) if decode_frames else None,
            "bit_rate": int(video_stream["bit_rate"]) if video_stream.get("bit_rate") else None,
            "tags": video_stream.get("tags") or {},
        },
        "audio": audio_info,
        "pyav_crosscheck": pyav_meta,
        "crosscheck_warnings": cross_checks,
        "vfr": {
            "is_vfr": vfr_report.is_vfr,
            "frame_count": vfr_report.frame_count,
            "r_frame_rate": format_rational(vfr_report.r_frame_rate) if vfr_report.r_frame_rate else None,
            "avg_frame_rate": format_rational(vfr_report.avg_frame_rate) if vfr_report.avg_frame_rate else None,
            "nominal_delta_ticks": vfr_report.nominal_delta_ticks,
            "unique_delta_ticks": vfr_report.unique_delta_ticks,
            "non_monotonic_pts_count": vfr_report.non_monotonic_pts_count,
            "duplicate_pts_count": vfr_report.duplicate_pts_count,
            "missing_pts_count": vfr_report.missing_pts_count,
            "max_delta_deviation_ms": vfr_report.max_delta_deviation_ms,
            "detection_method": vfr_report.detection_method,
            "warnings": vfr_report.warnings,
        },
    }
    return probe, frames


def write_frame_map_jsonl(frames: list[FrameTiming], out_path: Path) -> None:
    """Persist exact per-frame PTS/timebase table as JSONL for downstream phases."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for f in frames:
            row = {
                "frame_index": f.frame_index,
                "pts": f.pts,
                "dts": f.dts,
                "duration_ticks": f.duration_ticks,
                "time_base": format_rational(f.time_base),
                "pts_time_sec": format_rational(f.pts_time) if f.pts_time is not None else None,
                "duration_sec": format_rational(f.duration_sec) if f.duration_sec is not None else None,
                "is_keyframe": f.is_keyframe,
                "pict_type": f.pict_type,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
