"""Adversarial, positive, and negative unit tests for Phase 6 Multimodal Evidence Fusion (v0.6.0)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml

from mehtar.fusion.conflicts import build_conflict_register
from mehtar.fusion.evaluator import evaluate_fusion_human_csv
from mehtar.fusion.fusion import build_multimodal_fusion_beats
from mehtar.fusion.pipeline import run_phase6_fusion_pipeline
from mehtar.fusion.semantics import classify_semantic_beat_candidates
from mehtar.fusion.timeline import compute_overlap_sec, normalize_event_timebase


def test_timecode_shift_negative_pts_fps_diff_and_incomplete_span() -> None:
    # 1. Timecode drift (>20ms mismatch between PTS*time_base and start_sec)
    shifted = normalize_event_timebase(
        {"start_sec": 2.0, "end_sec": 2.5, "start_pts": 12800, "end_pts": 32000, "time_base": "1/12800", "fps_rational": "25/1", "start_frame": 50, "end_frame_exclusive": 63},
        source_id="S1", modality="asr_word", event_type="word_token", event_id="E_DRIFT", expected_fps_rational="25/1",
    )
    assert shifted["alignment_certainty"] != "EXACT_SOURCE_TIMEBASE"
    assert any("pts_sec_drift_ms" in x for x in shifted["timebase_issues"])

    # 2. Signed negative PTS preserved (never clamped to 0!)
    neg = normalize_event_timebase(
        {"start_sec": -0.04, "end_sec": 0.4, "start_pts": -512, "end_pts": 5120, "time_base": "1/12800", "fps_rational": "25/1", "start_frame": 0, "end_frame_exclusive": 10},
        source_id="S1", modality="vision", event_type="test", event_id="E_NEG", expected_fps_rational="25/1",
    )
    assert neg["has_negative_pts"] is True
    assert neg["start_pts"] == -512
    assert neg["alignment_certainty"] != "EXACT_SOURCE_TIMEBASE"

    # 3. Different FPS (24/1 vs expected 25/1)
    fps_diff = normalize_event_timebase(
        {"start_sec": 1.0, "end_sec": 2.0, "start_pts": 12800, "end_pts": 25600, "time_base": "1/12800", "fps_rational": "24/1", "start_frame": 24, "end_frame_exclusive": 48},
        source_id="REF", modality="vision", event_type="test", event_id="E_FPS", expected_fps_rational="25/1",
    )
    assert fps_diff["fps_mismatch"] is True
    assert fps_diff["alignment_certainty"] == "UNCERTAIN_TIMEBASE_CONFLICT"

    # 4. Incomplete span (end_sec=None)
    inc = normalize_event_timebase(
        {"start_sec": 1.0, "end_sec": None, "start_pts": 12800, "end_pts": None, "time_base": "1/12800", "fps_rational": "25/1", "start_frame": 25, "end_frame_exclusive": None},
        source_id="S1", modality="prosody", event_type="pause", event_id="E_INC", expected_fps_rational="25/1",
    )
    assert inc["alignment_certainty"] == "UNCERTAIN_INCOMPLETE_SPAN"

    # 5. Partial / FPS-diff / incomplete overlap handling
    ov_part, st_part = compute_overlap_sec(
        {"source_id": "S1", "start_sec": 1.0, "end_sec": 3.0, "fps_rational": "25/1"},
        {"source_id": "S1", "start_sec": 2.0, "end_sec": 4.0, "fps_rational": "25/1"},
    )
    assert ov_part == 1.0 and st_part == "PARTIAL_OVERLAP"
    ov_fps, st_fps = compute_overlap_sec(
        {"source_id": "S1", "start_sec": 1.0, "end_sec": 3.0, "fps_rational": "24/1"},
        {"source_id": "S1", "start_sec": 2.0, "end_sec": 4.0, "fps_rational": "25/1"},
    )
    assert ov_fps == 1.0 and st_fps == "PARTIAL_TIMEBASE_FPS_DIFF"
    ov_inc, st_inc = compute_overlap_sec(
        {"source_id": "S1", "start_sec": 1.0, "end_sec": None, "fps_rational": "25/1"},
        {"source_id": "S1", "start_sec": 1.0, "end_sec": 2.0, "fps_rational": "25/1"},
    )
    assert ov_inc is None and st_inc == "UNKNOWN_INCOMPLETE_SPAN"


def test_conflicting_numbers_and_uncertain_semantic_role() -> None:
    sem = classify_semantic_beat_candidates(
        raw_text="هزینه کمپ تابستونه شین ۷۵۰ هزار تومنه",
        disagreement_count=3,
        take_category="UNKNOWN",
        brief_beat_match=None,
        brand_terms=["شین", "کمپ تابستونه"],
    )
    assert sem["label_certainty"] == "CANDIDATE_NOT_VERIFIED"
    assert sem["semantic_accuracy_status"] == "NOT_ASSESSED"
    assert "750" in sem["critical_facts_protected"]["numbers_normalized_sequence"]
    assert "750_تومن" in sem["critical_facts_protected"]["prices_or_units"] or "750_تومنه" in sem["critical_facts_protected"]["prices_or_units"] or "750" in sem["critical_facts_protected"]["numbers_raw_preserved"]
    assert "3 overlapping" in sem["uncertainty_reason"]


def test_peak_without_word_pause_preservation_missing_witness_and_close_margin() -> None:
    groups = [
        {
            "group_id": "GRP_CLOSE",
            "is_complementary_unique": False,
            "has_critical_fact_conflict": False,
            "distinct_sources": ["A", "B"],
            "reference_beat": {"role": "closing", "expected_position": "end_only", "match_status": "MATCHED_BRIEF_BEAT"},
            "ranking": [
                {
                    "take_id": "T1", "source_id": "A", "segment_ids": ["A1"], "take_category": "COMPLETE_TAKE",
                    "comparison_verdict": "NEEDS_HUMAN_REVIEW", "start_sec": 1.0, "end_sec": 4.0,
                    "start_frame": 25, "end_frame_exclusive": 100, "start_pts": 12800, "end_pts": 51200,
                    "time_base": "1/12800", "fps_rational": "25/1",
                    "text_raw": "این دعوت دقیقاً برای توهه فقط صحنت کمه", "text_display": "این دعوت دقیقاً برای توهه فقط صحنت کمه",
                    "scores_uncalibrated": {"composite_0_100": 75.88},
                    "data_coverage": {"delivery_ratio": 1.0, "visual_ratio": 0.0, "content_ratio": 0.8},
                    "critical_blocks": [], "observations": {"delivery_obs": {}, "visual_obs": {}, "content_obs": {"disagreement_count": 1}, "flags": {}},
                },
                {
                    "take_id": "T2", "source_id": "B", "segment_ids": ["B1"], "take_category": "ALTERNATE_COVERAGE",
                    "comparison_verdict": "ALTERNATIVE", "start_sec": 1.0, "end_sec": 4.0,
                    "start_frame": 25, "end_frame_exclusive": 100, "start_pts": 12800, "end_pts": 51200,
                    "time_base": "1/12800", "fps_rational": "25/1",
                    "text_raw": "این دعوت دقیقاً برای توهه فقط صحنت تیمه", "text_display": "این دعوت دقیقاً برای توهه فقط صحنت تیمه",
                    "scores_uncalibrated": {"composite_0_100": 74.06},
                    "data_coverage": {"delivery_ratio": 1.0, "visual_ratio": 1.0, "content_ratio": 0.8},
                    "critical_blocks": [], "observations": {"delivery_obs": {}, "visual_obs": {}, "content_obs": {"disagreement_count": 1}, "flags": {}},
                },
            ],
            "hybrid_combination_proposal": None,
        },
        {
            "group_id": "GRP_COMP",
            "is_complementary_unique": True,
            "has_critical_fact_conflict": False,
            "distinct_sources": ["C"],
            "reference_beat": {"role": "hook", "match_status": "NOT_ASSESSED"},
            "ranking": [
                {
                    "take_id": "TC", "source_id": "C", "segment_ids": ["C1"], "take_category": "COMPLEMENTARY_DIALOGUE",
                    "comparison_verdict": "NEEDS_HUMAN_REVIEW", "start_sec": 0.0, "end_sec": 3.0,
                    "start_frame": 0, "end_frame_exclusive": 75, "start_pts": 0, "end_pts": 38400,
                    "time_base": "1/12800", "fps_rational": "25/1",
                    "text_raw": "خیلی از مربی‌های کاربلد زنجان", "text_display": "خیلی از مربی‌های کاربلد زنجان",
                    "scores_uncalibrated": {"composite_0_100": 55.0},
                    "data_coverage": {"delivery_ratio": 0.0, "visual_ratio": 0.0, "content_ratio": 0.8},
                    "critical_blocks": [], "observations": {"delivery_obs": {}, "visual_obs": {}, "content_obs": {"disagreement_count": 0}, "flags": {}},
                }
            ],
            "hybrid_combination_proposal": None,
        },
    ]
    conflicts = build_conflict_register(
        ranked_groups=groups, disagreements=[], timeline_stats={"negative_pts_count": 0, "fps_mismatch_count": 0},
        prosody_by_source={}, vision_uncertainty_by_source={},
    )
    c_types = {c["conflict_type"] for c in conflicts}
    assert "CLOSE_RANKING_MARGIN" in c_types
    assert "LEXICAL_TAKE_VARIANT" in c_types
    assert any(c["conflict_type"] == "CLOSE_RANKING_MARGIN" and c["blocks_auto_selection"] is True for c in conflicts)

    sem_beats = [
        {"beat_id": "SEM_CLOSE", "group_id": "GRP_CLOSE", "source_ids": ["A", "B"], "is_complementary_unique": False, "position_constraint": "end_only", "scenario_alignment_status": "MATCHED_BRIEF_BEAT", "semantic_classification": {"primary_candidate_role": "CLOSING_PAYOFF", "possible_roles": ["CLOSING_PAYOFF"], "label_certainty": "CANDIDATE_NOT_VERIFIED", "critical_facts_protected": {}}},
        {"beat_id": "SEM_COMP", "group_id": "GRP_COMP", "source_ids": ["C"], "is_complementary_unique": True, "position_constraint": None, "scenario_alignment_status": "NOT_ASSESSED", "semantic_classification": {"primary_candidate_role": "HOOK", "possible_roles": ["HOOK"], "label_certainty": "CANDIDATE_NOT_VERIFIED", "critical_facts_protected": {}}},
    ]
    tl_events = [
        # Loud acoustic peak with ZERO overlapping ASR word!
        {"event_id": "PK1", "source_id": "A", "modality": "prosody", "event_type": "acoustic_emphasis_peak", "start_sec": 2.0, "end_sec": 2.2, "fps_rational": "25/1", "payload": {"confidence": 0.6}},
        # Meaningful pause preserved!
        {"event_id": "PZ1", "source_id": "A", "modality": "prosody", "event_type": "pause_medium", "start_sec": 2.5, "end_sec": 3.1, "fps_rational": "25/1", "payload": {"confidence": 0.8}},
    ]
    fused = build_multimodal_fusion_beats(
        semantic_beats=sem_beats, ranked_groups=groups, timeline_events=tl_events, conflict_register=conflicts,
        vision_uncertainty_by_source={}, prosody_by_source={}, phase5_evidence_index=[], phase4_plots_by_source={},
    )
    b_close, b_comp = fused[0], fused[1]
    assert b_close["applied"] is False and b_close["final_take_selected"] is None
    assert b_close["evidence_vectors"]["continuity"]["lip_sync_feasibility"] == "UNKNOWN"
    m_types = [m["moment_type"] for m in b_close["editorial_moment_candidates"]]
    assert "acoustic_peak_no_word_evidence" in m_types
    assert "meaningful_pause_candidate" in m_types
    assert all(m["semantic_emphasis_claim"] is False and m["emotion_intent_claim"] is False for m in b_close["editorial_moment_candidates"])
    # Missing witness on complementary beat -> audio/visual conf is None (NEVER 0!), beat preserved!
    assert b_comp["is_complementary_unique"] is True
    assert b_comp["evidence_vectors"]["audio"]["confidence"] is None
    assert b_comp["evidence_vectors"]["visual"]["confidence"] is None


def test_policy_blocks_and_blank_evaluator_not_assessed(tmp_path: Path) -> None:
    cfg_src = yaml.safe_load((Path(__file__).resolve().parents[2] / "config" / "phase6_fusion.yaml").read_text(encoding="utf-8"))
    for bad in ("apply_cuts_or_edits", "delete_takes", "auto_select_final_take", "build_otio_or_timeline", "render_video", "allow_gemini_as_reference"):
        bad_cfg = {**cfg_src, "policy": {**cfg_src["policy"], bad: True}}
        p = tmp_path / f"bad_{bad}.yaml"
        p.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match=bad):
            run_phase6_fusion_pipeline(config_path=p, out_dir=tmp_path / "out")

    blank_csv = tmp_path / "ground_truth_review.csv"
    with blank_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["beat_id", "group_id", "primary_candidate_role", "conflict_count", "review_required", "human_verdict", "human_semantic_role", "human_selected_take_id", "notes"])
        w.writeheader()
        w.writerow({"beat_id": "B1", "group_id": "G1", "primary_candidate_role": "HOOK", "conflict_count": "1", "review_required": "True", "human_verdict": "", "human_semantic_role": "", "human_selected_take_id": "", "notes": ""})
    ev = evaluate_fusion_human_csv(blank_csv)
    assert ev["status"] == "NOT_ASSESSED"
    assert ev["semantic_beat_accuracy"] == "NOT_ASSESSED"
