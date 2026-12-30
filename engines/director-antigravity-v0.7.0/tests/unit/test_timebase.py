from fractions import Fraction

import pytest

from mehtar.timebase import (
    FrameTiming,
    analyze_vfr,
    assert_strict_frame_mapping,
    format_rational,
    format_timecode_ms,
    map_proxy_frame_to_source,
    map_time_to_frame,
    parse_rational,
)


def test_parse_and_format_rational() -> None:
    assert parse_rational("25/1") == Fraction(25, 1)
    assert parse_rational("30000/1001") == Fraction(30000, 1001)
    assert parse_rational("0/0") is None
    assert parse_rational("N/A") is None
    assert format_rational(Fraction(1000, 25)) == "40/1"
    assert format_timecode_ms(Fraction(65500, 1000)) == "01:05.500"


def test_analyze_vfr_detects_cfr() -> None:
    pts = [0, 512, 1024, 1536, 2048]
    report = analyze_vfr(
        pts_values=pts,
        time_base=Fraction(1, 12800),
        r_frame_rate=Fraction(25, 1),
        avg_frame_rate=Fraction(25, 1),
    )
    assert report.is_vfr is False
    assert report.nominal_delta_ticks == 512
    assert report.unique_delta_ticks == [512]
    assert report.warnings == []


def test_analyze_vfr_detects_variable_deltas_and_anomalies() -> None:
    # 1 tick = 1ms; deltas = 40, 80, 40 -> clearly VFR.
    report = analyze_vfr(
        pts_values=[0, 40, 120, 160],
        time_base=Fraction(1, 1000),
        r_frame_rate=Fraction(25, 1),
        avg_frame_rate=Fraction(1875, 100),
    )
    assert report.is_vfr is True
    assert report.max_delta_deviation_ms == 40.0
    assert any("VFR_DELTA_SPREAD_MS" in w for w in report.warnings)
    assert any("RATE_MISMATCH" in w for w in report.warnings)


def test_analyze_vfr_detects_non_monotonic_and_duplicate_pts() -> None:
    report = analyze_vfr(pts_values=[0, 40, 40, 30, None], time_base=Fraction(1, 1000))
    assert report.is_vfr is True
    assert report.duplicate_pts_count == 1
    assert report.non_monotonic_pts_count == 1
    assert report.missing_pts_count == 1


def test_map_time_to_frame_vfr_table() -> None:
    # Non-uniform frame times: 0.00s, 0.04s, 0.12s, 0.16s
    pts_sec = [Fraction(0, 1), Fraction(4, 100), Fraction(12, 100), Fraction(16, 100)]
    assert map_time_to_frame(Fraction(0, 1), pts_sec) == 0
    assert map_time_to_frame(Fraction(10, 100), pts_sec, mode="nearest_le") == 1
    assert map_time_to_frame(Fraction(10, 100), pts_sec, mode="nearest") == 2


def test_map_proxy_frame_to_source_ok() -> None:
    src = [Fraction(0, 1), Fraction(4, 100), Fraction(12, 100)]
    prx = [Fraction(0, 1), Fraction(4, 100), Fraction(12, 100)]
    idx, delta = map_proxy_frame_to_source(2, prx, src)
    assert idx == 2
    assert delta == Fraction(0, 1)


def test_assert_strict_frame_mapping_normalizes_start_offset() -> None:
    tb = Fraction(1, 1000)
    src = [
        FrameTiming(0, 100, 100, 40, tb, Fraction(100, 1000), Fraction(40, 1000), True),
        FrameTiming(1, 140, 140, 40, tb, Fraction(140, 1000), Fraction(40, 1000), False),
    ]
    prx = [
        FrameTiming(0, 0, 0, 40, tb, Fraction(0, 1000), Fraction(40, 1000), True),
        FrameTiming(1, 40, 40, 40, tb, Fraction(40, 1000), Fraction(40, 1000), False),
    ]
    res = assert_strict_frame_mapping(src, prx, max_tolerance_ms=1.0)
    assert res["passed"] is True
    assert res["max_abs_pts_error_ms"] == 0.0
