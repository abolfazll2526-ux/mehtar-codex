"""Integration tests verifying Phase 7 real-rush proposals, dual OTIO round-trips, and v0.6.0 preservation."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "workspace" / "phase7"
V060_ZIP = Path("/home/antigravity/mehtar-rush-engine-phase0-6-v0.6.0.zip")
V060_SHA256 = "583c7abb4d925c38c3ae5bdffa3b93e50b5e0ebd9ac3e61cf3b14dbaf426a7cc"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_phase7_deliverables_and_v060_preservation() -> None:
    for rel in (
        "edit_proposals.json",
        "technique_map.json",
        "decision_register.json",
        "timeline_path_a_c1532.otio",
        "timeline_path_b_c1534.otio",
        "otio_roundtrip_report.json",
        "evidence_index.json",
        "review_edit_workbench.html",
        "human_choice_review.csv",
        "benchmark.json",
    ):
        p = P7 / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing: {p}"

    assert list(P7.glob("*.mp4")) == [], "Zero rendered MP4 allowed in Phase 7!"
    assert (ROOT / "workspace" / "phase6" / "multimodal_fusion.json").exists()
    assert V060_ZIP.exists() and _sha256(V060_ZIP) == V060_SHA256

    for line in (ROOT / "inputs" / "BASELINE_SHA256.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, path_str = line.split(None, 1)
        p = Path(path_str) if Path(path_str).is_absolute() else (ROOT / path_str)
        assert _sha256(p) == expected, f"Baseline SHA drift: {p}"


def test_phase7_proposals_otio_and_shin_rules() -> None:
    import opentimelineio as otio

    ep = json.loads((P7 / "edit_proposals.json").read_text(encoding="utf-8"))
    tm = json.loads((P7 / "technique_map.json").read_text(encoding="utf-8"))
    dec = json.loads((P7 / "decision_register.json").read_text(encoding="utf-8"))
    otio_rep = json.loads((P7 / "otio_roundtrip_report.json").read_text(encoding="utf-8"))

    assert ep["standard_release_id"] == "MEHTAR-ART-DIRECTION-QC-1.0"
    assert ep["standard_rule_count_loaded"] == 105
    assert ep["applied"] is False and ep["final_take_selected"] is None
    assert ep["policy"]["render_video"] is False
    assert ep["policy"]["shin_eye_tracker"] is False
    assert ep["policy"]["shin_3d_camera_tracker"] is False
    assert ep["policy"]["shin_arrows"] is False
    assert ep["paths"]["PATH_A_C1532"]["validation_violations"] == []
    assert ep["paths"]["PATH_B_C1534"]["validation_violations"] == []

    # Verify closing line strictly at end on both A & B paths!
    for pname in ("PATH_A_C1532", "PATH_B_C1534"):
        beats = ep["paths"][pname]["beats"]
        assert beats[-1]["role"] == "CLOSING_PAYOFF"
        assert "زبون خنده" in beats[-1]["spoken_text"]
        assert all(b["applied"] is False and b["final_selected"] is False for b in beats)
        assert all(not b["shin_constraint_flags"]["eye_tracker_enabled"] for b in beats)
        assert all(not b["shin_constraint_flags"]["camera_tracker_3d_enabled"] for b in beats)
        assert all(not b["shin_constraint_flags"]["arrows_used"] for b in beats)
        assert all(b["transition_proposal"]["within_available_handles"] for b in beats)
        assert all(b["audio_source_id"] == b["video_source_id"] for b in beats)

    # Confirm both concepts exist per beat in technique_map.json.
    for b in tm["beats"]:
        assert b["primary_concept"] and b["alternate_concept"]
        assert b["primary_concept"] != b["alternate_concept"]
        assert b["applied"] is False

    # Confirm blocking decision kept OPEN.
    d_by_id = {d["decision_id"]: d for d in dec["decisions"]}
    assert d_by_id["DEC_001"]["status"] == "OPEN_NEEDS_HUMAN_CHOICE"
    assert d_by_id["DEC_002"]["status"] == "BLOCKED_PENDING_VERIFICATION"

    # Real OpenTimelineIO reopen check on BOTH draft files!
    for pname, fname in (("PATH_A_C1532", "timeline_path_a_c1532.otio"), ("PATH_B_C1534", "timeline_path_b_c1534.otio")):
        assert otio_rep[pname]["status"] == "ROUNDTRIP_OK"
        tl = otio.adapters.read_from_file(str(P7 / fname))
        assert len(tl.tracks) == 2
        assert len(list(tl.tracks[0])) == 8
        assert sum(len(c.markers) for c in tl.tracks[0]) == 8


def test_phase7_offline_workbench_links_and_blank_csv() -> None:
    ev_idx = json.loads((P7 / "evidence_index.json").read_text(encoding="utf-8"))
    for it in ev_idx:
        for k in ("audio_rel", "frame_rel"):
            if it.get(k):
                assert (P7 / it[k]).exists(), f"Broken link: {it[k]}"

    with (P7 / "human_choice_review.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 9  # 7 shared + BP_08A + BP_08B
    for r in rows:
        assert r["human_concept_choice"] == ""
        assert r["human_take_choice"] == ""
        assert r["human_cut_approval"] == ""
        assert r["notes"] == ""

    wb = (P7 / "review_edit_workbench.html").read_text(encoding="utf-8")
    assert not re.search(r"https?://", wb, re.IGNORECASE)
