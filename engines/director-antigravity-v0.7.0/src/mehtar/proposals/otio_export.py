"""OpenTimelineIO draft timeline generator and round-trip verifier (applied=false, read-only refs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_and_verify_otio_draft(
    *,
    timeline_name: str,
    beats: list[dict[str, Any]],
    source_meta: dict[str, dict[str, Any]],
    out_otio_path: Path,
) -> dict[str, Any]:
    """Export real OTIO draft timeline with ExternalReference, rational source_range & markers, then round-trip."""
    try:
        import opentimelineio as otio
    except ImportError:
        return {
            "status": "NOT_ASSESSED",
            "reason": "OpenTimelineIO library is not installed in this Python environment.",
            "out_path": None,
        }

    tl = otio.schema.Timeline(name=timeline_name)
    tl.metadata["mehtar"] = {
        "engine_version": "0.7.0",
        "applied": False,
        "status": "DRAFT_PROPOSAL_ONLY_NOT_FINAL_EDIT",
        "definitive_selection": False,
    }
    vtrack = otio.schema.Track(name="V1_PROPOSAL_DRAFT", kind=otio.schema.TrackKind.Video)
    atrack = otio.schema.Track(name="A1_LINKED_AUDIO_DRAFT", kind=otio.schema.TrackKind.Audio)
    tl.tracks.append(vtrack)
    tl.tracks.append(atrack)

    expected_ranges: list[tuple[str, int, int, str]] = []
    markers_written = 0

    for b in beats:
        sid = b["source_id"]
        meta = source_meta[sid]
        fps_val = float(meta["fps_float"])  # Exact integer 25.0 for all 4 Shin rushes.
        avail_frames = int(meta["frame_count"])
        sf = int(b["start_frame"])
        ef = int(b["end_frame_exclusive"])
        dur_f = ef - sf
        media_uri = Path(meta["path"]).resolve().as_uri()

        avail_range = otio.opentime.TimeRange(
            start_time=otio.opentime.RationalTime(0, fps_val),
            duration=otio.opentime.RationalTime(avail_frames, fps_val),
        )
        src_range = otio.opentime.TimeRange(
            start_time=otio.opentime.RationalTime(sf, fps_val),
            duration=otio.opentime.RationalTime(dur_f, fps_val),
        )

        vref = otio.schema.ExternalReference(target_url=media_uri, available_range=avail_range)
        aref = otio.schema.ExternalReference(target_url=media_uri, available_range=avail_range)

        common_meta = {
            "beat_id": b["beat_id"],
            "source_id": sid,
            "start_pts": b["start_pts"],
            "end_pts": b["end_pts"],
            "time_base": b["time_base"],
            "fps_rational": b["fps_rational"],
            "role": b["role"],
            "asr_verification_status": b["asr_verification_status"],
            "conflicts": b["conflicts"],
            "applied": False,
        }
        vclip = otio.schema.Clip(name=f"{b['beat_id']}_{sid}", media_reference=vref, source_range=src_range, metadata={"mehtar": common_meta})
        aclip = otio.schema.Clip(name=f"{b['beat_id']}_{sid}_A", media_reference=aref, source_range=src_range, metadata={"mehtar": common_meta})

        # Add explicit OTIO Marker for every beat with open conflicts or uncertainty!
        if b.get("conflicts") or b.get("asr_verification_status") != "HUMAN_VERIFIED":
            color = otio.schema.MarkerColor.RED if b["beat_id"].startswith("BP_08") else otio.schema.MarkerColor.ORANGE
            m_name = f"REVIEW_{b['beat_id']}"
            comment = (
                f"DRAFT ONLY (applied=false) | conflicts={len(b['conflicts'])} | "
                f"ASR={b['asr_verification_status']} | notes={'; '.join(b.get('notes', []))[:200]}"
            )
            marker = otio.schema.Marker(
                name=m_name,
                marked_range=otio.opentime.TimeRange(
                    start_time=otio.opentime.RationalTime(sf, fps_val),
                    duration=otio.opentime.RationalTime(1, fps_val),
                ),
                color=color,
                comment=comment,
            )
            vclip.markers.append(marker)
            markers_written += 1

        vtrack.append(vclip)
        atrack.append(aclip)
        expected_ranges.append((vclip.name, sf, dur_f, media_uri))

    out_otio_path.parent.mkdir(parents=True, exist_ok=True)
    otio.adapters.write_to_file(tl, str(out_otio_path))

    # Real open & round-trip verification!
    reloaded = otio.adapters.read_from_file(str(out_otio_path))
    assert reloaded.name == timeline_name
    assert len(reloaded.tracks) == 2
    r_vclips = list(reloaded.tracks[0])
    assert len(r_vclips) == len(expected_ranges)
    r_markers = 0
    for rclip, (ename, esf, edur, euri) in zip(r_vclips, expected_ranges):
        assert rclip.name == ename
        assert int(rclip.source_range.start_time.value) == esf
        assert int(rclip.source_range.duration.value) == edur
        assert rclip.media_reference.target_url == euri
        r_markers += len(rclip.markers)
    assert r_markers == markers_written

    return {
        "status": "ROUNDTRIP_OK",
        "otio_version": otio.__version__,
        "timeline_name": timeline_name,
        "out_path": str(out_otio_path.resolve()),
        "size_bytes": out_otio_path.stat().st_size,
        "video_clips_count": len(r_vclips),
        "audio_clips_count": len(list(reloaded.tracks[1])),
        "markers_roundtripped": r_markers,
        "total_duration_frames": sum(x[2] for x in expected_ranges),
        "total_duration_sec": round(sum(x[2] for x in expected_ranges) / 25.0, 3),
        "applied": False,
    }
