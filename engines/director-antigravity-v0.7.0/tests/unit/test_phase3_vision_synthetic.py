import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from mehtar.vision.camera_flow import build_background_mask, estimate_camera_motion
from mehtar.vision.evaluator import evaluate_vision_human_csv
from mehtar.vision.events import detect_vision_events
from mehtar.vision.geometry import assess_eye_gaze_strict
from mehtar.vision.pipeline import run_phase3_vision_pipeline


def test_camera_flow_separates_camera_pan_from_person_motion_and_flags_low_texture() -> None:
    rng = np.random.default_rng(7)
    h, w = 240, 320
    # Textured background image with random dots/squares.
    base = np.zeros((h, w), dtype=np.uint8)
    for _ in range(250):
        x = int(rng.integers(5, w - 15))
        y = int(rng.integers(5, h - 15))
        cv2.rectangle(base, (x, y), (x + 8, y + 8), int(rng.integers(80, 240)), -1)

    cfg = {"min_bg_keypoints": 15, "min_inliers": 10, "min_inlier_ratio": 0.55, "min_bg_laplacian_var": 12.0}
    bg_mask = build_background_mask(h, w, [(0.3, 0.25, 0.7, 0.95)], dilate_px=8)

    # Case 1: Person moves inside masked bbox, background is static -> camera dx/dy ~= 0.
    moved_person = base.copy()
    cv2.circle(moved_person, (160, 120), 30, 220, -1)
    res_person = estimate_camera_motion(base, moved_person, bg_mask, cfg)
    assert res_person["camera_motion_status"] == "SOLVED"
    assert abs(res_person["dx_px"]) < 0.5 and abs(res_person["dy_px"]) < 0.5

    # Case 2: True camera pan of (+5.0 px, -3.0 px) -> RANSAC recovers (+5, -3).
    m_shift = np.float32([[1, 0, 5.0], [0, 1, -3.0]])
    panned = cv2.warpAffine(base, m_shift, (w, h))
    res_pan = estimate_camera_motion(base, panned, bg_mask, cfg)
    assert res_pan["camera_motion_status"] == "SOLVED"
    assert abs(res_pan["dx_px"] - 5.0) < 0.5
    assert abs(res_pan["dy_px"] - (-3.0)) < 0.5

    # Case 3: Flat low-texture wall -> UNKNOWN (never fabricates camera solve!).
    flat = np.full((h, w), 128, dtype=np.uint8)
    res_flat = estimate_camera_motion(flat, flat, bg_mask, cfg)
    assert res_flat["camera_motion_status"] == "UNKNOWN"


def test_gaze_unknown_on_glare_occlusion_and_normal_blink_not_error() -> None:
    cfg_gaze = {"glare_unknown_ratio": 0.04, "ear_closed_threshold": 0.19, "max_reliable_head_abs_yaw_deg": 28.0, "max_reliable_head_abs_pitch_deg": 22.0, "dark_frame_unknown_ratio": 0.32}
    g_glare = assess_eye_gaze_strict(
        head_pose={"pitch_deg": -2.0, "yaw_deg": 0.0, "roll_deg": 0.0},
        ear_mean=0.28,
        iris_vertical_ratio=0.5,
        glare_info={"max_glare_ratio": 0.12, "max_dark_border_ratio": 0.05, "max_red_frame_ratio": 0.04},
        blendshapes={},
        cfg_gaze=cfg_gaze,
    )
    assert g_glare["eye_gaze_status"] == "UNKNOWN"
    assert g_glare["glasses_suspected"] is True
    assert any("glasses_glare" in r for r in g_glare["unknown_reasons"])

    # Verify rotation matrix sign convention (positive OpenGL X-rot -> chin down -> negative pitch_deg).
    from mehtar.vision.geometry import rotation_matrix_to_head_pose_deg
    import math
    rad = math.radians(15.0)
    rx = np.eye(4)
    rx[1, 1] = math.cos(rad); rx[1, 2] = -math.sin(rad)
    rx[2, 1] = math.sin(rad); rx[2, 2] = math.cos(rad)
    pose_down = rotation_matrix_to_head_pose_deg(rx)
    assert pose_down["pitch_deg"] < -14.0

    # Synthetic 3-frame blink (120ms at 25fps) must be NORMAL_NON_ERROR, NOT look-down.
    rows = []
    for i in range(20):
        closed = i in (5, 6, 7)
        rows.append({
            "source_id": "SYN",
            "frame_index": i,
            "pts": i * 512,
            "time_base": "1/12800",
            "fps_rational": "25/1",
            "time_sec": i * 0.04,
            "frame_dur_sec": 0.04,
            "face_detected": True,
            "face_bbox_norm": [0.25, 0.25, 0.75, 0.65],
            "head_pose": {"pitch_deg": 0.0, "yaw_deg": 0.0, "roll_deg": 0.0},
            "ear_mean": 0.12 if closed else 0.29,
            "mar": 0.04,
            "gaze": {"eye_gaze_status": "UNKNOWN" if closed else "ASSESSED", "eye_gaze_vertical_ratio": None if closed else 0.5, "glasses_suspected": False},
            "hand_max_velocity_norm": 0.0,
            "camera": {"camera_motion_status": "SOLVED", "translation_mag_px": 0.1, "rotation_deg": 0.0},
            "quality": {"frame_motion_mad": 3.0, "sharpness_face_laplacian": 200.0},
        })
    evs = detect_vision_events("SYN", rows, {"blink_max_ms": 450.0}, {})
    blink_evs = [e for e in evs if e["event_type"] == "blink_normal"]
    assert len(blink_evs) == 1
    assert blink_evs[0]["editorial_severity"] == "NORMAL_NON_ERROR"
    assert not any(e["event_type"].startswith("possible_look_down") for e in evs)


def test_vision_policy_blocks_tracker_and_identity(tmp_path: Path) -> None:
    manifest = tmp_path / "m.json"
    manifest.write_text('{"sources": []}', encoding="utf-8")
    for key in ("apply_eye_tracker_to_edit", "apply_3d_camera_tracker_to_edit", "perform_identity_recognition"):
        bad = tmp_path / f"{key}.yaml"
        bad.write_text(yaml.safe_dump({key: True}), encoding="utf-8")
        with pytest.raises(ValueError, match=key):
            run_phase3_vision_pipeline(manifest, bad, tmp_path / "out")


def test_vision_evaluator_not_assessed_and_synthetic(tmp_path: Path) -> None:
    cols = ["event_id", "source_id", "event_type", "start_sec", "end_sec", "start_frame", "end_frame_exclusive", "editorial_severity", "human_verdict", "human_start_ms_verified", "human_end_ms_verified", "notes"]
    blank = tmp_path / "blank.csv"
    with blank.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        w.writerow({"event_id": "E1", "source_id": "C1517", "event_type": "possible_look_down_head", "start_sec": "1.0", "end_sec": "2.0", "human_verdict": ""})
    assert evaluate_vision_human_csv(blank)["status"] == "NOT_ASSESSED"

    synth = tmp_path / "synth.csv"
    with synth.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        w.writerow({"event_id": "E1", "start_sec": "1.0", "end_sec": "2.0", "human_verdict": "TRUE_POSITIVE", "human_start_ms_verified": "1040", "human_end_ms_verified": "2080"})
        w.writerow({"event_id": "E2", "start_sec": "3.0", "end_sec": "4.0", "human_verdict": "FALSE_POSITIVE"})
    res = evaluate_vision_human_csv(synth)
    assert res["precision"] == 0.5
    assert res["median_boundary_error_ms"] == 60.0
