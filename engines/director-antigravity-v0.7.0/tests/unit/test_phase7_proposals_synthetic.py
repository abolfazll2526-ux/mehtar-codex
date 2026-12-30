"""Adversarial & negative tests covering all 12 Phase 7 Edit Proposal requirements (v0.7.0)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from mehtar.proposals.otio_export import build_and_verify_otio_draft
from mehtar.proposals.pipeline import run_phase7_proposals_pipeline
from mehtar.proposals.standards import load_mehtar_standard, resolve_rule_ids
from mehtar.proposals.validators import validate_edit_proposal


def _meta() -> dict[str, dict]:
    return {
        "C1517": {"path": "/tmp/C1517.mp4", "frame_count": 288, "fps_rational": "25/1", "fps_float": 25.0},
        "C1531": {"path": "/tmp/C1531.mp4", "frame_count": 288, "fps_rational": "25/1", "fps_float": 25.0},
        "C1532": {"path": "/tmp/C1532.mp4", "frame_count": 768, "fps_rational": "25/1", "fps_float": 25.0},
        "C1534": {"path": "/tmp/C1534.mp4", "frame_count": 192, "fps_rational": "25/1", "fps_float": 25.0},
    }


def _base_beat(**overrides) -> dict:
    b = {
        "beat_id": "B1",
        "source_id": "C1517",
        "role": "HOOK",
        "start_frame": 10,
        "end_frame_exclusive": 60,
        "start_pts": 5120,
        "end_pts": 30720,
        "time_base": "1/12800",
        "fps_rational": "25/1",
        "timeline_in_frame": 0,
        "timeline_out_frame_exclusive": 50,
        "spoken_text": "خیلی از مربی‌های زنجان ۵ سال سابقه دارند",
        "caption_text_proposed": "خیلی از مربی‌های زنجان ۵ سال سابقه دارند",
        "asr_verification_status": "UNVERIFIED_ASR",
        "conflicts": [],
        "evidence_ids": ["EV1"],
        "transition_proposal": {"required_head_handle_frames": 4, "required_tail_handle_frames": 4},
        "shin_constraint_flags": {"eye_tracker_enabled": False, "camera_tracker_3d_enabled": False, "arrows_used": False},
        "applied": False,
        "final_selected": False,
        "lip_sync_feasibility": "NOT_ASSESSED",
        "notes": [],
    }
    b.update(overrides)
    return b


def test_all_12_adversarial_failure_modes_caught() -> None:
    meta = _meta()
    conflicts = [{"conflict_id": "CONF_BLOCK", "blocks_auto_selection": True}]

    # 1. Range outside source, 2. Negative PTS, 3. FPS diff, 4. Overlap, 6. Number mismatch,
    # 8. Definitive selection on open conflict, 9. Hybrid unknown lip-sync, 10. Missing witness,
    # 11. Transition exceeding handle, 12. Shin violations!
    bad_beats = [
        _base_beat(beat_id="OUT_RNG", start_frame=280, end_frame_exclusive=300, timeline_in_frame=0, timeline_out_frame_exclusive=20),
        _base_beat(beat_id="NEG_PTS", start_pts=-512, timeline_in_frame=10, timeline_out_frame_exclusive=60),  # also overlap!
        _base_beat(beat_id="FPS_DIFF", fps_rational="24/1", timeline_in_frame=60, timeline_out_frame_exclusive=110),
        _base_beat(beat_id="NUM_MM", caption_text_proposed="خیلی از مربی‌های زنجان ۹ سال سابقه دارند", timeline_in_frame=110, timeline_out_frame_exclusive=160),
        _base_beat(beat_id="OPEN_SEL", conflicts=["CONF_BLOCK"], applied=True, final_selected=True, timeline_in_frame=160, timeline_out_frame_exclusive=210),
        _base_beat(beat_id="HYBRID_LIP", audio_source_id="C1532", video_source_id="C1534", lip_sync_feasibility="UNKNOWN", timeline_in_frame=210, timeline_out_frame_exclusive=260),
        _base_beat(beat_id="NO_EV", evidence_ids=[], timeline_in_frame=260, timeline_out_frame_exclusive=310),
        _base_beat(beat_id="BAD_HANDLE", start_frame=2, end_frame_exclusive=287, transition_proposal={"required_head_handle_frames": 8, "required_tail_handle_frames": 8}, timeline_in_frame=310, timeline_out_frame_exclusive=595),
        _base_beat(beat_id="SHIN_BAD", shin_constraint_flags={"eye_tracker_enabled": True, "camera_tracker_3d_enabled": True, "arrows_used": True}, timeline_in_frame=595, timeline_out_frame_exclusive=645),
    ]
    # Note: omit C1531 & C1532 -> triggers #7 COMPLEMENTARY_BEAT_DELETED!
    viols = validate_edit_proposal(beats=bad_beats, source_meta=meta, conflicts=conflicts, required_complementary_sources={"C1517", "C1531", "C1532"})
    codes = {v["code"] for v in viols}
    for expected_code in (
        "OUT_OF_SOURCE_RANGE",
        "NEGATIVE_PTS_DETECTED",
        "FPS_MISMATCH",
        "TIMELINE_OVERLAP",
        "NUMBER_OR_FACT_MISMATCH",
        "COMPLEMENTARY_BEAT_DELETED",
        "DEFINITIVE_SELECTION_WITH_OPEN_CONFLICT",
        "HYBRID_LIP_SYNC_UNKNOWN",
        "MISSING_EVIDENCE_WITNESS",
        "TRANSITION_EXCEEDS_HEAD_HANDLE",
        "TRANSITION_EXCEEDS_TAIL_HANDLE",
        "SHIN_FORBIDDEN_EYE_TRACKER",
        "SHIN_FORBIDDEN_3D_CAMERA_TRACKER",
        "SHIN_FORBIDDEN_ARROWS",
    ):
        assert expected_code in codes, f"Missing expected violation {expected_code}; got {codes}"

    # 5. Wrong dialogue order: closing phrase placed BEFORE body/CTA!
    order_beats = [
        _base_beat(beat_id="CLOSE_EARLY", source_id="C1532", role="CLOSING_PAYOFF", spoken_text="زبون خنده بچه‌ها رو بلدی", timeline_in_frame=0, timeline_out_frame_exclusive=50),
        _base_beat(beat_id="CTA_LATE", source_id="C1532", role="CTA", spoken_text="همین الان رزومت رو بفرست", timeline_in_frame=50, timeline_out_frame_exclusive=100),
    ]
    v_ord = validate_edit_proposal(beats=order_beats, source_meta=meta, conflicts=[], required_complementary_sources={"C1532"})
    assert any(v["code"] == "WRONG_DIALOGUE_ORDER_CLOSING_EARLY" for v in v_ord)


def test_standard_loader_and_policy_blocks(tmp_path: Path) -> None:
    std_path = Path(__file__).resolve().parents[2] / "inputs" / "standards" / "mehtar_standard_v1" / "MEHTAR-Standard-Rules-v1.0.json"
    std = load_mehtar_standard(std_path)
    assert std["release_id"] == "MEHTAR-ART-DIRECTION-QC-1.0"
    assert std["rule_count"] == 105
    res = resolve_rule_ids(std, ["MHT-04-04", "MHT-05-07", "MHT-12-02"])
    assert len(res) == 3
    with pytest.raises(KeyError):
        resolve_rule_ids(std, ["MHT-99-99"])

    cfg_src = yaml.safe_load((Path(__file__).resolve().parents[2] / "config" / "phase7_proposals.yaml").read_text(encoding="utf-8"))
    for bad in ("apply_edits_or_cuts", "render_video", "auto_select_final_take", "shin_allow_eye_tracker", "shin_allow_3d_camera_tracker", "shin_allow_arrows", "allow_gemini_as_reference"):
        bad_cfg = {**cfg_src, "policy": {**cfg_src["policy"], bad: True}}
        p = tmp_path / f"bad_{bad}.yaml"
        p.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match=bad):
            run_phase7_proposals_pipeline(config_path=p, out_dir=tmp_path / "out")


def test_otio_draft_roundtrip_synthetic(tmp_path: Path) -> None:
    meta = _meta()
    beat = _base_beat(beat_id="BP_TEST", source_id="C1517", start_frame=8, end_frame_exclusive=103, conflicts=["CONF_001"])
    rep = build_and_verify_otio_draft(
        timeline_name="SYN_ROUNDTRIP",
        beats=[beat],
        source_meta=meta,
        out_otio_path=tmp_path / "syn.otio",
    )
    assert rep["status"] == "ROUNDTRIP_OK"
    assert rep["video_clips_count"] == 1
    assert rep["markers_roundtripped"] == 1
    assert rep["applied"] is False
