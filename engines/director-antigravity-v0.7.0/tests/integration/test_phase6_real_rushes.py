"""Integration tests verifying real Phase 6 Multimodal Evidence Fusion outputs and v0.5.0 preservation."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P6 = ROOT / "workspace" / "phase6"
V050_ZIP = Path("/home/antigravity/mehtar-rush-engine-phase0-5-v0.5.0.zip")
V050_SHA256 = "f858897b8297c8aa8deffa8db55a447bb6b6b42b7bd1f71ae64aac403202b688"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_phase6_deliverables_and_v050_preservation() -> None:
    for rel in (
        "evidence_timeline.json",
        "semantic_beats.json",
        "multimodal_fusion.json",
        "conflict_register.json",
        "evidence_index.json",
        "review_fusion_workbench.html",
        "ground_truth_review.csv",
        "fusion_evaluation.json",
        "benchmark.json",
    ):
        p = P6 / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing: {p}"

    # No OTIO or edited video emitted in Phase 6!
    assert list(P6.glob("*.otio")) == []
    assert list(P6.glob("*.mp4")) == []

    assert (ROOT / "workspace" / "phase5" / "candidate_rankings.json").exists()
    assert V050_ZIP.exists() and _sha256(V050_ZIP) == V050_SHA256

    for line in (ROOT / "inputs" / "BASELINE_SHA256.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, path_str = line.split(None, 1)
        p = Path(path_str) if Path(path_str).is_absolute() else (ROOT / path_str)
        assert _sha256(p) == expected, f"Baseline SHA drift: {p}"


def test_phase6_fusion_contract_conflicts_and_word_merge() -> None:
    tl = json.loads((P6 / "evidence_timeline.json").read_text(encoding="utf-8"))
    sem = json.loads((P6 / "semantic_beats.json").read_text(encoding="utf-8"))
    fus = json.loads((P6 / "multimodal_fusion.json").read_text(encoding="utf-8"))
    cr = json.loads((P6 / "conflict_register.json").read_text(encoding="utf-8"))
    ev = json.loads((P6 / "fusion_evaluation.json").read_text(encoding="utf-8"))

    assert tl["word_merge_warnings"] == []
    assert tl["stats"]["by_modality"]["asr_word"] == 144
    assert sem["semantic_accuracy_status"] == "NOT_ASSESSED"
    assert fus["applied"] is False
    assert fus["final_takes_selected_count"] == 0
    assert fus["policy"]["build_otio_or_timeline"] is False
    assert fus["policy"]["render_video"] is False
    assert fus["policy"]["allow_gemini_as_reference"] is False

    # Confirm exact contract fields on every beat & complementary beats preserved.
    req_keys = {
        "beat_id", "source_ranges", "text_candidates", "semantic_role_candidates",
        "evidence_vectors", "visual_events", "prosody_events", "confidence",
        "conflicts", "review_required", "evidence_ids", "editorial_constraints",
        "applied", "final_take_selected",
    }
    comp_sources = []
    for b in fus["beats"]:
        assert req_keys.issubset(b.keys())
        assert b["applied"] is False
        assert b["final_take_selected"] is None
        assert b["speaker_label"] == "UNKNOWN"
        assert {"audio", "visual", "content", "continuity"} == set(b["evidence_vectors"].keys())
        if b["is_complementary_unique"]:
            comp_sources.append(sorted({r["source_id"] for r in b["source_ranges"]}))
    assert ["C1517"] in comp_sources
    assert ["C1531"] in comp_sources
    assert ["C1532"] in comp_sources

    # Confirm required conflicts preserved explicitly.
    c_types = {c["conflict_type"] for c in cr["conflicts"]}
    for must in (
        "CLOSE_RANKING_MARGIN",
        "LEXICAL_TAKE_VARIANT",
        "AUDIO_VS_VISUAL_TRADEOFF",
        "LIP_SYNC_FEASIBILITY_UNKNOWN",
        "PHASE4_F0_CEILING_500HZ",
        "PHASE4_ELEVATED_NOISE_FLOOR",
        "PHASE3_GLASSES_GLARE_GAZE_UNKNOWN",
        "FOREGROUND_DARK_OBJECT_NOT_IN_PROXY_METRIC",
        "OBSERVED_WARMER_SMILE_VARIANT",
    ):
        assert must in c_types, f"Missing conflict {must}"

    assert ev["status"] == "NOT_ASSESSED"


def test_phase6_evidence_links_csv_and_offline_html() -> None:
    ev_idx = json.loads((P6 / "evidence_index.json").read_text(encoding="utf-8"))
    assert len(ev_idx) > 0
    for it in ev_idx:
        for k in ("audio_rel", "frame_rel", "plot_rel"):
            if it.get(k):
                assert (P6 / it[k]).exists(), f"Broken link: {it[k]}"

    with (P6 / "ground_truth_review.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    for r in rows:
        assert r["human_verdict"] == ""
        assert r["human_semantic_role"] == ""
        assert r["human_selected_take_id"] == ""
        assert r["notes"] == ""

    wb = (P6 / "review_fusion_workbench.html").read_text(encoding="utf-8")
    assert not re.search(r"https?://", wb, re.IGNORECASE)
