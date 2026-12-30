import json
from fractions import Fraction
from pathlib import Path

import pytest

from mehtar.speech.frame_mapper import load_source_frame_map


def test_frame_mapper_exact_25fps_and_24fps_separation(tmp_path: Path) -> None:
    fm25 = tmp_path / "c1517.jsonl"
    rows25 = [
        {"frame_index": i, "pts": i * 512, "duration_ticks": 512, "time_base": "1/12800", "pts_time_sec": f"{i}/25"}
        for i in range(50)
    ]
    fm25.write_text("\n".join(json.dumps(r) for r in rows25), encoding="utf-8")

    fm24 = tmp_path / "ref.jsonl"
    rows24 = [
        {"frame_index": i, "pts": i * 500, "duration_ticks": 500, "time_base": "1/12000", "pts_time_sec": f"{i}/24"}
        for i in range(48)
    ]
    fm24.write_text("\n".join(json.dumps(r) for r in rows24), encoding="utf-8")

    m25 = load_source_frame_map("C1517", fm25, "25/1")
    m24 = load_source_frame_map("REF", fm24, "24/1")

    s25 = m25.span_to_timebase(1.0, 1.2)
    s24 = m24.span_to_timebase(1.0, 1.2)
    assert s25["start_frame"] == 25 and s25["end_frame_exclusive"] == 30
    assert s24["start_frame"] == 24 and s24["end_frame_exclusive"] == 29
    assert s25["fps_rational"] == "25/1" and s24["fps_rational"] == "24/1"


def test_frame_mapper_handles_vfr_non_uniform_pts(tmp_path: Path) -> None:
    fm_vfr = tmp_path / "vfr.jsonl"
    pts_list = [0, 40, 120, 160, 280]
    rows = [
        {"frame_index": i, "pts": p, "duration_ticks": 40, "time_base": "1/1000", "pts_time_sec": f"{p}/1000"}
        for i, p in enumerate(pts_list)
    ]
    fm_vfr.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    mv = load_source_frame_map("VFR", fm_vfr, None)
    span = mv.span_to_timebase(0.05, 0.17)
    assert span["start_frame"] == 1
    assert span["end_frame_exclusive"] == 4


def test_frame_mapper_rejects_non_monotonic_pts(tmp_path: Path) -> None:
    fm_bad = tmp_path / "bad.jsonl"
    rows = [
        {"frame_index": 0, "pts": 0, "duration_ticks": 40, "time_base": "1/1000", "pts_time_sec": "0/1000"},
        {"frame_index": 1, "pts": 80, "duration_ticks": 40, "time_base": "1/1000", "pts_time_sec": "80/1000"},
        {"frame_index": 2, "pts": 40, "duration_ticks": 40, "time_base": "1/1000", "pts_time_sec": "40/1000"},
    ]
    fm_bad.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Non-monotonic"):
        load_source_frame_map("BAD", fm_bad, None)
