"""Integration tests validating Phase 4 real-rush outputs, invariants, and v0.3.0 preservation."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P4 = ROOT / "workspace" / "phase4"
V030_ZIP = Path("/home/antigravity/mehtar-rush-engine-phase0-3-v0.3.0.zip")
V030_SHA256 = "9c59f6945457d5e2d61c6e4e2a3aaf81fb9e8d1dde4ef347d6b17990212461a2"
SOURCES = ("C1517", "C1531", "C1532", "C1534")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_phase4_deliverables_and_preservation() -> None:
    required = [
        P4 / "prosody.json",
        P4 / "rhythm_events.json",
        P4 / "emphasis_candidates.json",
        P4 / "benchmark.json",
        P4 / "prosody_ground_truth_review.csv",
        P4 / "prosody_evaluation.json",
        P4 / "review_prosody_workbench.html",
        P4 / "evidence" / "evidence_index.json",
    ]
    for path in required:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty: {path}"

    # Verify v0.3.0 ZIP and Phase 3 outputs untouched.
    assert (ROOT / "workspace" / "phase3" / "performance.json").exists()
    assert V030_ZIP.exists()
    assert _sha256(V030_ZIP) == V030_SHA256

    # Verify baseline raw input hashes untouched.
    baseline_txt = (ROOT / "inputs" / "BASELINE_SHA256.txt").read_text(encoding="utf-8")
    for line in baseline_txt.splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel_or_abs = line.split(None, 1)
        p = Path(rel_or_abs) if Path(rel_or_abs).is_absolute() else (ROOT / rel_or_abs)
        assert p.exists(), f"Baseline file missing: {p}"
        assert _sha256(p) == expected_hash, f"Baseline SHA256 drift: {p}"


def test_phase4_policy_timebase_and_invariants() -> None:
    prosody = json.loads((P4 / "prosody.json").read_text(encoding="utf-8"))
    rhythm = json.loads((P4 / "rhythm_events.json").read_text(encoding="utf-8"))
    emph = json.loads((P4 / "emphasis_candidates.json").read_text(encoding="utf-8"))
    ev_eval = json.loads((P4 / "prosody_evaluation.json").read_text(encoding="utf-8"))
    bench = json.loads((P4 / "benchmark.json").read_text(encoding="utf-8"))

    for doc in (prosody, rhythm, emph, bench):
        pol = doc["policy"]
        assert pol["execution_mode"] == "CPU_ONLY"
        assert pol["use_unverified_asr_text"] is False
        assert pol["apply_cuts_or_effects"] is False
        assert pol["choose_takes"] is False
        assert pol["guess_speaker_identity"] is False
        assert pol["allow_paid_apis"] is False
        assert pol["allow_external_upload"] is False
        assert pol["allow_gemini_as_reference"] is False
        assert pol["raw_sources_unchanged"] is True

    assert set(prosody["by_source"].keys()) == set(SOURCES)
    for sid in SOURCES:
        s = prosody["by_source"][sid]
        assert s["fps_rational"] == "25/1"
        assert s["speaker_label"] == "UNKNOWN"
        assert s["semantic_emphasis_status"] == "NOT_ASSESSED"
        assert s["emotion_intent_status"] == "NOT_ASSESSED"
        assert (P4 / s["features_jsonl_rel"]).exists()
        plot_p = P4 / s["plot_rel"]
        assert plot_p.exists() and plot_p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert (P4 / s["full_audio_rel"]).exists()

    assert rhythm["total_events"] == len(rhythm["events"])
    assert rhythm["total_events"] > 0
    for ev in rhythm["events"]:
        assert ev["start_frame"] < ev["end_frame_exclusive"]
        assert ev["start_pts"] <= ev["end_pts"]
        assert ev["speaker_label"] == "UNKNOWN"
        assert ev["applied"] is False
        assert ev["semantic_emphasis_status"] == "NOT_ASSESSED"
        assert ev["emotion_intent_status"] == "NOT_ASSESSED"

    assert len(rhythm["control_windows"]) > 0
    for cue in emph["editorial_cue_candidates"]:
        assert cue["applied"] is False
        assert cue["editorial_decision"] == "PROPOSAL_ONLY_NO_EFFECT_OR_CUT_APPLIED"
        assert cue["speaker_label"] == "UNKNOWN"

    assert ev_eval["status"] == "NOT_ASSESSED"
    assert ev_eval["precision"] == "NOT_ASSESSED"
    assert ev_eval["recall"] == "NOT_ASSESSED"
    assert ev_eval["semantic_emphasis_accuracy"] == "NOT_ASSESSED"
    assert bench["peak_rss_mb"] > 0


def test_phase4_evidence_csv_and_offline_workbench() -> None:
    prosody = json.loads((P4 / "prosody.json").read_text(encoding="utf-8"))
    ev_index = json.loads((P4 / "evidence" / "evidence_index.json").read_text(encoding="utf-8"))
    assert len(ev_index) > 0
    groups = {e["group"] for e in ev_index}
    assert "positive" in groups and "control_negative" in groups

    for item in ev_index:
        wav_p = P4 / item["rel_path"]
        assert wav_p.exists() and wav_p.stat().st_size > 44
        with wave.open(str(wav_p), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000
            assert wf.getnframes() > 0

    csv_path = P4 / "prosody_ground_truth_review.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(ev_index)
    assert any(r["category"] == "control_negative" for r in rows)
    for r in rows:
        assert r["human_verdict"] == ""
        assert r["human_start_ms_verified"] == ""
        assert r["human_end_ms_verified"] == ""
        assert r["notes"] == ""
        assert r["speaker_label"] == "UNKNOWN"
        if r["audio_evidence_rel"]:
            assert (P4 / r["audio_evidence_rel"]).exists()

    wb = (P4 / "review_prosody_workbench.html").read_text(encoding="utf-8")
    assert not re.search(r"https?://", wb, re.IGNORECASE), "External URL found in offline workbench"
    for sid in SOURCES:
        s = prosody["by_source"][sid]
        assert s["plot_rel"] in wb
        assert s["full_audio_rel"] in wb
