import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from mehtar.media_probe import probe_media
from mehtar.timebase import FrameTiming, assert_strict_frame_mapping, map_proxy_frame_to_source, map_time_to_frame


def test_vfr_mapping_rejects_drift_and_mismatch() -> None:
    src = [Fraction(0, 1), Fraction(4, 100), Fraction(10, 100)]
    drifted = [Fraction(0, 1), Fraction(5, 100), Fraction(10, 100)]
    with pytest.raises(ValueError, match="drift"):
        map_proxy_frame_to_source(1, drifted, src, max_tolerance_sec=Fraction(1, 1000))

    with pytest.raises(ValueError, match="mismatch"):
        map_proxy_frame_to_source(0, src[:2], src)

    with pytest.raises(ValueError, match="Non-monotonic"):
        map_time_to_frame(Fraction(1, 100), [Fraction(0, 1), Fraction(8, 100), Fraction(4, 100)])

    with pytest.raises(ValueError, match="precedes"):
        map_time_to_frame(Fraction(-1, 100), src)

    tb = Fraction(1, 1000)
    f_src = [FrameTiming(0, 0, 0, 40, tb, Fraction(0, 1), Fraction(40, 1000), True)]
    f_prx = [
        FrameTiming(0, 0, 0, 40, tb, Fraction(0, 1), Fraction(40, 1000), True),
        FrameTiming(1, 40, 40, 40, tb, Fraction(40, 1000), Fraction(40, 1000), False),
    ]
    with pytest.raises(ValueError, match="Frame count mismatch"):
        assert_strict_frame_mapping(f_src, f_prx)


def test_real_synthetic_vfr_video_detected(tmp_path: Path) -> None:
    """Build a real variable-frame-rate MKV via FFmpeg (concat timestamps) and assert VFR detection."""
    seg1 = tmp_path / "s1.mp4"
    seg2 = tmp_path / "s2.mp4"
    lst = tmp_path / "list.txt"
    vfr_out = tmp_path / "vfr_sample.mkv"

    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=160x160:r=25:d=0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(seg1)],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=blue:s=160x160:r=10:d=0.6", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(seg2)],
        check=True,
    )
    # Build true VFR MKV with explicit irregular frame intervals using image/concat or ffmpeg concat filter?
    # Concat demuxer with different timebases / fps into mkv preserves variable PTS timestamps cleanly.
    vfr_mp4 = tmp_path / "vfr_real.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=160x160:rate=25:duration=1",
            "-vf", "select='eq(n,0)+eq(n,1)+eq(n,4)+eq(n,5)+eq(n,12)+eq(n,13)+eq(n,20)'",
            "-fps_mode", "vfr",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(vfr_mp4),
        ],
        check=True,
    )
    probe, frames = probe_media(vfr_mp4, decode_frames=True)
    assert len(frames) == 7
    assert probe["vfr"]["is_vfr"] is True
    assert len(probe["vfr"]["unique_delta_ticks"]) >= 2
    assert vfr_out.exists() is False and lst.exists() is False
