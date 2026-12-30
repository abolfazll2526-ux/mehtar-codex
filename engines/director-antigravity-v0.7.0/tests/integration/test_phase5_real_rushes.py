"""Integration tests verifying real Phase 5 outputs on C1517/C1531/C1532/C1534 and v0.4.0 preservation."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P5 = ROOT / "workspace" / "phase5"
V040_ZIP = Path("/home/antigravity/mehtar-rush-engine-phase0-4-v0.4.0.zip")
V040_SHA256 = "961a38c877f54a2381e2c572a8cd87bb0e0ff79f4b4e3bb8e9118448135a030b"
VALID_VERDICTS = {"PREFERRED_CANDIDATE", "ALTERNATIVE", "INCOMPARABLE", "NEEDS_HUMAN_REVIEW"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_phase5_artifacts_and_prior_preservation() -> None:
    for rel in (
        "take_groups.json",
        "take_comparison.json",
        "candidate_rankings.json",
        "review_take_workbench.html",
        "ground_truth_review.csv",
        "takes_evaluation.json",
        "benchmark.json",
        "evidence/evidence_index.json",
    ):
        p = P5 / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing: {p}"

    assert (ROOT / "workspace" / "phase4" / "prosody.json").exists()
    assert V040_ZIP.exists() and _sha256(V040_ZIP) == V040_SHA256

    for line in (ROOT / "inputs" / "BASELINE_SHA256.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, path_str = line.split(None, 1)
        p = Path(path_str) if Path(path_str).is_absolute() else (ROOT / path_str)
        assert _sha256(p) == expected, f"Baseline SHA drift: {p}"


def test_phase5_grouping_uncertainties_and_no_auto_selection() -> None:
    groups_doc = json.loads((P5 / "take_groups.json").read_text(encoding="utf-8"))
    comp_doc = json.loads((P5 / "take_comparison.json").read_text(encoding="utf-8"))
    rank_doc = json.loads((P5 / "candidate_rankings.json").read_text(encoding="utf-8"))
    eval_doc = json.loads((P5 / "takes_evaluation.json").read_text(encoding="utf-8"))

    assert rank_doc["applied"] is False
    assert rank_doc["definitive_winners_count"] == 0
    assert rank_doc["calibration_status"] == "UNCALIBRATED_INITIAL_HEURISTIC"
    assert comp_doc["policy"]["auto_select_final_take"] is False
    assert comp_doc["policy"]["build_timeline_or_render"] is False
    assert comp_doc["policy"]["allow_gemini_as_reference"] is False
    assert comp_doc["policy"]["raw_sources_unchanged"] is True
    assert groups_doc["timebase_errors"] == []

    # Verify non-take crew cues isolated (C1532 countdown & C1534 "یک").
    nt_classes = {x["classification"] for x in groups_doc["non_take_items"]}
    assert "NON_TAKE_CREW_CUE" in nt_classes

    # Verify C1517, C1531, and C1532 CTA preserved as complementary unique beats,
    # AND closing-line retakes from C1532 + C1534 grouped together!
    complementary_sources = [g["distinct_sources"] for g in groups_doc["groups"] if g["is_complementary_unique"]]
    assert ["C1517"] in complementary_sources
    assert ["C1531"] in complementary_sources
    assert ["C1532"] in complementary_sources

    closing_groups = [
        g for g in groups_doc["groups"]
        if set(g["distinct_sources"]) == {"C1532", "C1534"}
    ]
    assert len(closing_groups) == 1, "Expected C1532 & C1534 closing takes in one comparable group"

    # Check Phase 4 uncertainty propagation (C1517 elevated noise + F0 500Hz ceiling hits).
    all_ranked = [t for g in rank_doc["groups"] for t in g["ranking"]]
    for rt in all_ranked:
        assert rt["comparison_verdict"] in VALID_VERDICTS
        assert rt["applied"] is False
        assert rt["is_definitive_winner"] is False
        assert rt["human_verified"] is False
        assert rt["speaker_label"] == "UNKNOWN"
        assert rt["start_frame"] < rt["end_frame_exclusive"]
        assert rt["start_sec"] < rt["end_sec"]
    c1517_rt = next(t for t in all_ranked if t["source_id"] == "C1517")
    assert c1517_rt["observations"]["flags"]["elevated_ambient_noise_floor"] is True
    assert any("کف نویز" in u for u in c1517_rt["uncertainties"])
    assert any(t["observations"]["flags"]["f0_ceiling_500hz_hits"] > 0 for t in all_ranked)

    assert eval_doc["status"] == "NOT_ASSESSED"
    assert eval_doc["preferred_candidate_agreement"] == "NOT_ASSESSED"


def test_phase5_evidence_csv_and_offline_html() -> None:
    ev_idx = json.loads((P5 / "evidence" / "evidence_index.json").read_text(encoding="utf-8"))
    assert len(ev_idx) > 0
    for it in ev_idx:
        wp = P5 / it["audio_rel"]
        fp = P5 / it["frame_rel"]
        assert wp.exists() and wp.stat().st_size > 44
        assert fp.exists() and fp.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        with wave.open(str(wp), "rb") as wf:
            assert wf.getnchannels() == 1 and wf.getframerate() == 16000 and wf.getnframes() > 0

    with (P5 / "ground_truth_review.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(ev_idx)
    for r in rows:
        assert r["human_verdict"] == ""
        assert r["human_preferred_take_id"] == ""
        assert r["human_equivalence_verified"] == ""
        assert r["notes"] == ""
        assert r["speaker_label"] == "UNKNOWN"

    wb = (P5 / "review_take_workbench.html").read_text(encoding="utf-8")
    assert not re.search(r"https?://", wb, re.IGNORECASE)
    for it in ev_idx:
        assert it["audio_rel"] in wb
        assert it["frame_rel"] in wb
