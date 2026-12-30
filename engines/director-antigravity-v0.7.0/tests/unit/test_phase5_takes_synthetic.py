"""Adversarial, positive, and negative unit tests for Phase 5 Take Comparison (v0.5.0)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml

from mehtar.takes.evaluator import evaluate_takes_human_csv
from mehtar.takes.grouping import build_take_groups
from mehtar.takes.pipeline import run_phase5_takes_pipeline
from mehtar.takes.scoring import compute_take_evidence_metrics, score_and_rank_group


def _cfg() -> dict:
    return yaml.safe_load((Path(__file__).resolve().parents[2] / "config" / "phase5_takes.yaml").read_text(encoding="utf-8"))


def _seg(sid: str, seg_id: str, s: float, e: float, txt: str, fps: str = "25/1", conf: float = 0.85, sf: int | None = None, ef: int | None = None) -> dict:
    sf_v = int(round(s * 25)) if sf is None else sf
    ef_v = max(sf_v + 1, int(round(e * 25))) if ef is None else ef
    return {
        "segment_id": seg_id,
        "source_id": sid,
        "start_sec": s,
        "end_sec": e,
        "start_sec_rational": f"{int(s*100)}/100",
        "end_sec_rational": f"{int(e*100)}/100",
        "start_pts": int(round(s * 12800)),
        "end_pts": int(round(e * 12800)),
        "time_base": "1/12800",
        "fps_rational": fps,
        "start_frame": sf_v,
        "end_frame_exclusive": ef_v,
        "text_raw": txt,
        "text_display": txt,
        "event_type": "speech",
        "confidence": conf,
    }


def _prosody_rows(s: float, e: float, rms_db: float = -19.0, flatness: float = 0.002, f0_hz: float | None = 220.0) -> list[dict]:
    rows = []
    t = s
    while t <= e:
        rows.append({"t": round(t, 3), "in_vad": True, "rms_dbfs": rms_db, "spectral_flatness": flatness, "f0_hz": f0_hz})
        t += 0.05
    return rows


def _landmark_rows(sf: int, ef: int, sharp_face: float = 1500.0, hi235: float = 0.14, hi250: float = 0.05, hand_count: int = 1, gaze_status: str = "UNKNOWN") -> list[dict]:
    rows = []
    for fi in range(sf, ef):
        rows.append(
            {
                "frame_index": fi,
                "face_detected": True,
                "hand_count": hand_count,
                "head_pose": {"pitch_deg": 2.0, "yaw_deg": 5.0, "roll_deg": 0.0},
                "gaze": {"eye_gaze_status": gaze_status},
                "camera": {"camera_motion_status": "VALID"},
                "quality": {
                    "luma_mean": 140.0,
                    "sharpness_face_laplacian": sharp_face,
                    "sharpness_full_laplacian": 360.0,
                    "highlight_ge235_ratio_proxy": hi235,
                    "highlight_ge250_ratio_proxy": hi250,
                    "shadow_clip_le16_ratio": 0.05,
                    "face_overlaps_lower_text_zone": False,
                    "hands_or_body_overlap_lower_text_zone": False,
                },
            }
        )
    return rows


def test_similar_dialogue_with_different_number_is_blocked_as_conflict() -> None:
    cfg = _cfg()
    segs = [
        _seg("A", "A1", 0.0, 3.0, "هزینه دوره تابستونه شین ۵۰۰ هزار تومنه"),
        _seg("B", "B1", 0.0, 3.0, "هزینه دوره تابستونه شین ۷۰۰ هزار تومنه"),
    ]
    groups, _, tb_errs = build_take_groups(
        segments=segs, countdowns=[], suspicious_tokens=[], disagreements=[],
        ref_beats=[], brand_terms=["شین"], expected_fps_by_source={"A": "25/1", "B": "25/1"}, cfg=cfg,
    )
    assert tb_errs == []
    assert len(groups) == 1
    g = groups[0]
    assert g["has_critical_fact_conflict"] is True
    assert g["group_type"] == "UNKNOWN_EQUIVALENCE_CONFLICT"
    assert all(t["take_category"] == "UNKNOWN" for t in g["takes"])
    assert any("number_mismatch" in m for p in g["pairwise_links"] for m in p["critical_fact_mismatches"])

    ranked = score_and_rank_group(
        group=g,
        metrics_by_take={
            t["take_id"]: compute_take_evidence_metrics(
                take=t, prosody_frames=None, prosody_baseline=None, rhythm_events=[],
                landmark_frames=None, vision_events=[], words_in_take=[], cfg=cfg,
            )
            for t in g["takes"]
        },
        cfg=cfg,
    )
    assert ranked["definitive_winner"] is None
    assert all(t["comparison_verdict"] == "NEEDS_HUMAN_REVIEW" for t in ranked["ranking"])


def test_incomplete_dialogue_and_word_correction_echo_blocked() -> None:
    cfg = _cfg()
    segs = [
        _seg("S1", "S1_1", 1.0, 6.0, "این دعوت دقیقاً برای توهه که زبون خنده بچه‌ها رو بلدی و فقط صحنت تیمه"),
        _seg("S1", "S1_2", 6.1, 6.9, "فقط صحنه تیمه"),
        _seg("S1", "S1_3", 9.0, 10.2, "این دعوت دقیقاً برای"),
        _seg("S2", "S2_1", 1.0, 6.0, "این دعوت دقیقاً برای توهه که زبون خنده بچه‌ها رو بلدی و فقط صحنت کمه"),
    ]
    groups, _, _ = build_take_groups(
        segments=segs, countdowns=[], suspicious_tokens=[], disagreements=[],
        ref_beats=[], brand_terms=["شین"], expected_fps_by_source={"S1": "25/1", "S2": "25/1"}, cfg=cfg,
    )
    assert len(groups) == 1
    cats = {t["segment_ids"][0]: t["take_category"] for t in groups[0]["takes"]}
    assert cats["S1_2"] == "WORD_CORRECTION"
    assert cats["S1_3"] == "RESTART"
    assert cats["S1_1"] in {"COMPLETE_TAKE", "ALTERNATE_COVERAGE"}
    assert cats["S2_1"] in {"COMPLETE_TAKE", "ALTERNATE_COVERAGE"}

    ranked = score_and_rank_group(
        group=groups[0],
        metrics_by_take={
            t["take_id"]: compute_take_evidence_metrics(
                take=t, prosody_frames=_prosody_rows(t["start_sec"], t["end_sec"]),
                prosody_baseline={"noise_floor_dbfs_p15": -52.0, "median_onset_rate_per_voiced_sec": 3.5},
                rhythm_events=[], landmark_frames=_landmark_rows(t["start_frame"], t["end_frame_exclusive"]),
                vision_events=[], words_in_take=[], cfg=cfg,
            )
            for t in groups[0]["takes"]
        },
        cfg=cfg,
    )
    verdicts = {t["segment_ids"][0]: t["comparison_verdict"] for t in ranked["ranking"]}
    assert verdicts["S1_2"] == "NEEDS_HUMAN_REVIEW"
    assert verdicts["S1_3"] == "NEEDS_HUMAN_REVIEW"
    assert all(t["speaker_label"] == "UNKNOWN" for t in ranked["ranking"])


def test_loud_but_unintelligible_is_penalized_not_rewarded() -> None:
    cfg = _cfg()
    segs = [
        _seg("LOUD", "L1", 0.0, 4.0, "این دعوت دقیقاً برای توهه که زبون خنده بچه‌ها رو بلدی فقط صحنت کمه", conf=0.40),
        _seg("CLEAN", "C1", 0.0, 4.0, "این دعوت دقیقاً برای توهه که زبون خنده بچه‌ها رو بلدی فقط صحنت کمه", conf=0.90),
    ]
    diffs = [
        {"disagreement_id": "D1", "source_id": "LOUD", "start_sec": 0.5, "end_sec": 1.5},
        {"disagreement_id": "D2", "source_id": "LOUD", "start_sec": 2.0, "end_sec": 3.0},
    ]
    groups, _, _ = build_take_groups(
        segments=segs, countdowns=[], suspicious_tokens=[], disagreements=diffs,
        ref_beats=[], brand_terms=[], expected_fps_by_source={"LOUD": "25/1", "CLEAN": "25/1"}, cfg=cfg,
    )
    g = groups[0]
    m_map = {}
    for t in g["takes"]:
        if t["source_id"] == "LOUD":
            m_map[t["take_id"]] = compute_take_evidence_metrics(
                take=t, prosody_frames=_prosody_rows(0.0, 4.0, rms_db=-12.0, flatness=0.38),
                prosody_baseline={"noise_floor_dbfs_p15": -40.0, "median_onset_rate_per_voiced_sec": 3.5},
                rhythm_events=[], landmark_frames=_landmark_rows(0, 100), vision_events=[], words_in_take=[], cfg=cfg,
            )
        else:
            m_map[t["take_id"]] = compute_take_evidence_metrics(
                take=t, prosody_frames=_prosody_rows(0.0, 4.0, rms_db=-20.0, flatness=0.001),
                prosody_baseline={"noise_floor_dbfs_p15": -52.0, "median_onset_rate_per_voiced_sec": 3.5},
                rhythm_events=[], landmark_frames=_landmark_rows(0, 100), vision_events=[], words_in_take=[], cfg=cfg,
            )
    ranked = score_and_rank_group(group=g, metrics_by_take=m_map, cfg=cfg)
    assert ranked["ranking"][0]["source_id"] == "CLEAN"
    loud_item = next(x for x in ranked["ranking"] if x["source_id"] == "LOUD")
    assert "loud_but_unintelligible" in loud_item["critical_blocks"]
    assert loud_item["comparison_verdict"] == "NEEDS_HUMAN_REVIEW"


def test_mehtar_prefers_better_delivery_over_prettier_image_and_proposes_hybrid() -> None:
    cfg = _cfg()
    segs = [
        _seg("DELIV_STAR", "D1", 0.0, 4.0, "این دعوت دقیقاً برای توهه که زبون خنده بچه‌ها رو بلدی فقط صحنت کمه", conf=0.88),
        _seg("VIS_STAR", "V1", 0.0, 4.0, "این دعوت دقیقاً برای توهه که زبون خنده بچه‌ها رو بلدی فقط صحنت کمه", conf=0.88),
    ]
    groups, _, _ = build_take_groups(
        segments=segs, countdowns=[], suspicious_tokens=[], disagreements=[],
        ref_beats=[], brand_terms=[], expected_fps_by_source={"DELIV_STAR": "25/1", "VIS_STAR": "25/1"}, cfg=cfg,
    )
    g = groups[0]
    m_map = {}
    for t in g["takes"]:
        if t["source_id"] == "DELIV_STAR":
            # Great clean audio & dynamic range; slightly softer/brighter but recoverable image.
            m_map[t["take_id"]] = compute_take_evidence_metrics(
                take=t, prosody_frames=_prosody_rows(0.0, 4.0, rms_db=-18.0, flatness=0.001),
                prosody_baseline={"noise_floor_dbfs_p15": -56.0, "median_onset_rate_per_voiced_sec": 3.5},
                rhythm_events=[{"source_id": "DELIV_STAR", "start_sec": 1.0, "end_sec": 1.6, "event_type": "pause_medium", "category": "rhythm"}],
                landmark_frames=_landmark_rows(0, 100, sharp_face=1180.0, hi235=0.22, hi250=0.07, hand_count=0),
                vision_events=[], words_in_take=[], cfg=cfg,
            )
            # Add dynamic range variation so observable DR is high.
            for idx, r in enumerate(t.get("_dummy", [])):
                pass
            m_map[t["take_id"]]["delivery_obs"]["dynamic_range_p95_p5_db"] = 28.0
        else:
            # Prettier sharper image, weaker noisy delivery.
            m_map[t["take_id"]] = compute_take_evidence_metrics(
                take=t, prosody_frames=_prosody_rows(0.0, 4.0, rms_db=-22.0, flatness=0.08),
                prosody_baseline={"noise_floor_dbfs_p15": -36.0, "median_onset_rate_per_voiced_sec": 6.2},
                rhythm_events=[
                    {"source_id": "VIS_STAR", "start_sec": 0.5, "end_sec": 0.9, "event_type": "noise_or_high_floor_segment", "category": "unknown_quarantine"},
                    {"source_id": "VIS_STAR", "start_sec": 1.5, "end_sec": 1.9, "event_type": "overlap_or_spectral_shift_unknown", "category": "unknown_quarantine"},
                ],
                landmark_frames=_landmark_rows(0, 100, sharp_face=1820.0, hi235=0.08, hi250=0.02, hand_count=1),
                vision_events=[], words_in_take=[], cfg=cfg,
            )
            m_map[t["take_id"]]["delivery_obs"]["dynamic_range_p95_p5_db"] = 12.0

    ranked = score_and_rank_group(group=g, metrics_by_take=m_map, cfg=cfg)
    assert ranked["ranking"][0]["source_id"] == "DELIV_STAR"
    assert ranked["ranking"][0]["observations"]["delivery_obs"]["pause_events_preserved"] == 1
    assert ranked["hybrid_combination_proposal"] is not None
    assert ranked["hybrid_combination_proposal"]["delivery_audio_source_id"] == "DELIV_STAR"
    assert ranked["hybrid_combination_proposal"]["visual_picture_source_id"] == "VIS_STAR"
    assert ranked["hybrid_combination_proposal"]["applied"] is False
    assert ranked["applied"] is False
    assert ranked["definitive_winner"] is None


def test_missing_data_is_not_scored_zero_and_complementary_beats_preserved() -> None:
    cfg = _cfg()
    segs = [
        _seg("A", "A1", 0.0, 4.0, "من پریا محمدی ام مؤسس خانه بازی شین"),
        _seg("B", "B1", 0.0, 4.0, "خیلی از مربی‌های کاربلد زنجان دلشون پر از ایده و شوقه"),
    ]
    groups, _, _ = build_take_groups(
        segments=segs, countdowns=[], suspicious_tokens=[], disagreements=[],
        ref_beats=[], brand_terms=["شین", "زنجان"], expected_fps_by_source={"A": "25/1", "B": "25/1"}, cfg=cfg,
    )
    assert len(groups) == 2
    assert all(g["is_complementary_unique"] for g in groups)
    assert all(g["takes"][0]["take_category"] == "COMPLEMENTARY_DIALOGUE" for g in groups)

    g = groups[0]
    t = g["takes"][0]
    m = compute_take_evidence_metrics(
        take=t, prosody_frames=None, prosody_baseline=None, rhythm_events=[],
        landmark_frames=None, vision_events=[], words_in_take=[], cfg=cfg,
    )
    ranked = score_and_rank_group(group=g, metrics_by_take={t["take_id"]: m}, cfg=cfg)
    rt = ranked["ranking"][0]
    assert rt["scores_uncalibrated"]["delivery_expression_0_100"] is None
    assert rt["scores_uncalibrated"]["visual_quality_0_100"] is None
    assert rt["scores_uncalibrated"]["composite_0_100"] is not None  # Renormalized over content ONLY, NOT zeroed!
    assert rt["scores_uncalibrated"]["composite_0_100"] > 60.0
    assert rt["data_coverage"]["overall_ratio"] < 0.35
    assert "scenario_beat_match" in rt["data_coverage"]["unassessed_subcriteria"]


def test_inconsistent_timebase_and_fps_mismatch_rejected() -> None:
    cfg = _cfg()
    bad_segs = [
        _seg("X", "BAD_TIME", 5.0, 3.0, "زمان معکوس"),
        _seg("X", "BAD_FRAME", 1.0, 2.0, "فریم معکوس", sf=50, ef=40),
        _seg("X", "BAD_FPS", 1.0, 2.0, "نرخ فریم متفاوت ۲۴ به جای ۲۵", fps="24/1"),
        _seg("X", "GOOD", 1.0, 3.0, "دیالوگ سالم و معتبر"),
    ]
    groups, _, tb_errs = build_take_groups(
        segments=bad_segs, countdowns=[], suspicious_tokens=[], disagreements=[],
        ref_beats=[], brand_terms=[], expected_fps_by_source={"X": "25/1"}, cfg=cfg,
    )
    assert len(tb_errs) == 3
    err_ids = {e["segment_id"] for e in tb_errs}
    assert err_ids == {"BAD_TIME", "BAD_FRAME", "BAD_FPS"}
    assert len(groups) == 1
    assert groups[0]["takes"][0]["segment_ids"] == ["GOOD"]


def test_policy_blocks_and_blank_evaluator_not_assessed(tmp_path: Path) -> None:
    cfg = _cfg()
    for bad in ("allow_paid_apis", "apply_cuts_or_effects", "build_timeline_or_render", "auto_select_final_take", "guess_speaker_identity"):
        bad_cfg = {**cfg, "policy": {**cfg["policy"], bad: True}}
        p = tmp_path / f"bad_{bad}.yaml"
        p.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match=bad):
            run_phase5_takes_pipeline(config_path=p, out_dir=tmp_path / "out")

    blank_csv = tmp_path / "ground_truth_review.csv"
    with blank_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["group_id", "take_id", "human_verdict", "human_preferred_take_id", "human_equivalence_verified", "notes"])
        w.writeheader()
        w.writerow({"group_id": "G1", "take_id": "T1", "human_verdict": "", "human_preferred_take_id": "", "human_equivalence_verified": "", "notes": ""})
    ev = evaluate_takes_human_csv(blank_csv)
    assert ev["status"] == "NOT_ASSESSED"
    assert ev["preferred_candidate_agreement"] == "NOT_ASSESSED"
    assert "never counted as human validation" in ev["note"]
