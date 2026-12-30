"""Frame-by-frame observational performance vision event detector.

Strictly observational: NEVER applies cuts, Eye Tracking, or 3D Camera Tracking.
Key guarantees:
- Normal blinks (`<= blink_max_ms`) are tagged `NORMAL_NON_ERROR` (NOT edit errors).
- Head-pose look-down and eye-gaze look-down are strictly separate events.
- Camera shake/pan events ONLY fire on `camera_motion_status == "SOLVED"`.
"""

from __future__ import annotations

from typing import Any


def _runs(flags: list[bool], min_len: int = 1) -> list[tuple[int, int]]:
    """Return inclusive-exclusive index runs [start_i, end_i_excl) where flags[i] is True."""
    out: list[tuple[int, int]] = []
    start: int | None = None
    for i, val in enumerate(flags):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    if start is not None and len(flags) - start >= min_len:
        out.append((start, len(flags)))
    return out


def _build_event(
    *,
    source_id: str,
    event_id: str,
    event_type: str,
    rows: list[dict[str, Any]],
    s_i: int,
    e_i: int,
    confidence: float | None,
    editorial_severity: str,
    details: dict[str, Any],
) -> dict[str, Any]:
    first = rows[s_i]
    last = rows[e_i - 1]
    dur_ms = round((float(last["time_sec"]) - float(first["time_sec"]) + (1.0 / 25.0)) * 1000.0, 2)
    return {
        "event_id": event_id,
        "source_id": source_id,
        "event_type": event_type,
        "start_frame": int(first["frame_index"]),
        "end_frame_exclusive": int(last["frame_index"]) + 1,
        "start_pts": int(first["pts"]),
        "end_pts": int(last["pts"]),
        "time_base": first["time_base"],
        "fps_rational": first["fps_rational"],
        "start_sec": round(float(first["time_sec"]), 4),
        "end_sec": round(float(last["time_sec"]) + float(last.get("frame_dur_sec", 0.04)), 4),
        "duration_ms": dur_ms,
        "confidence": confidence,
        "editorial_severity": editorial_severity,
        "observational_only": True,
        "evidence_frame_index": int((first["frame_index"] + last["frame_index"]) // 2),
        "review_status": "NORMAL_NON_ERROR" if editorial_severity == "NORMAL_NON_ERROR" else "PENDING_REVIEW",
        "details": details,
    }


def detect_vision_events(
    source_id: str,
    frame_rows: list[dict[str, Any]],
    cfg_events: dict[str, Any],
    cfg_flow: dict[str, Any],
) -> list[dict[str, Any]]:
    if not frame_rows:
        return []

    ear_thr = 0.19
    blink_max_ms = float(cfg_events.get("blink_max_ms", 450.0))
    head_pitch_abs = float(cfg_events.get("head_look_down_pitch_deg", -10.0))
    head_rel_drop = float(cfg_events.get("head_look_down_rel_drop_deg", -6.5))
    head_min_f = int(cfg_events.get("head_look_down_min_frames", 6))
    gaze_thr = float(cfg_events.get("gaze_look_down_ratio_threshold", 0.63))
    gaze_min_f = int(cfg_events.get("gaze_look_down_min_frames", 6))
    hand_vel_thr = float(cfg_events.get("hand_motion_vel_threshold", 0.032))
    hand_min_f = int(cfg_events.get("hand_motion_min_frames", 4))
    blur_ratio = float(cfg_events.get("blur_drop_ratio_vs_median", 0.58))
    blur_min_f = int(cfg_events.get("blur_drop_min_frames", 4))
    edge_margin = float(cfg_events.get("face_edge_margin_norm", 0.015))
    pause_mad_max = 1.6
    pause_min_f = int(cfg_events.get("visual_pause_min_frames", 15))
    shake_px = float(cfg_flow.get("shake_translation_px_threshold", 2.0))
    shake_deg = float(cfg_flow.get("shake_rotation_deg_threshold", 0.25))

    pitches = [r["head_pose"]["pitch_deg"] for r in frame_rows if r.get("head_pose") is not None]
    median_pitch = sorted(pitches)[len(pitches) // 2] if pitches else 0.0

    sharps = [
        r["quality"]["sharpness_face_laplacian"]
        for r in frame_rows
        if r["quality"].get("sharpness_face_laplacian") is not None
    ]
    median_face_sharp = sorted(sharps)[len(sharps) // 2] if sharps else None

    events: list[dict[str, Any]] = []
    ev_num = 0

    def next_id(prefix: str) -> str:
        nonlocal ev_num
        ev_num += 1
        return f"{source_id}_V_{prefix}_{ev_num:03d}"

    # 1. Eye closures -> split cleanly into NORMAL blink vs prolonged closure.
    eye_closed_flags = [
        bool(r.get("face_detected") and r.get("ear_mean") is not None and float(r["ear_mean"]) < ear_thr)
        for r in frame_rows
    ]
    for s_i, e_i in _runs(eye_closed_flags, min_len=2):
        dur_ms = (e_i - s_i) * float(frame_rows[s_i].get("frame_dur_sec", 0.04)) * 1000.0
        min_ear = min(float(frame_rows[k]["ear_mean"]) for k in range(s_i, e_i))
        glare_any = any(bool(frame_rows[k]["gaze"].get("glasses_suspected")) for k in range(s_i, e_i))
        if dur_ms <= blink_max_ms:
            events.append(
                _build_event(
                    source_id=source_id, event_id=next_id("BLINK"), event_type="blink_normal",
                    rows=frame_rows, s_i=s_i, e_i=e_i,
                    confidence=0.6 if glare_any else 0.8,
                    editorial_severity="NORMAL_NON_ERROR",
                    details={"min_ear": min_ear, "glasses_suspected": glare_any, "note": "Normal blink; NOT an edit error or look-down."},
                )
            )
        else:
            events.append(
                _build_event(
                    source_id=source_id, event_id=next_id("EYESHUT"), event_type="prolonged_eye_closure",
                    rows=frame_rows, s_i=s_i, e_i=e_i,
                    confidence=0.55 if glare_any else 0.72,
                    editorial_severity="CANDIDATE_REVIEW",
                    details={"min_ear": min_ear, "glasses_suspected": glare_any},
                )
            )

    # 2. Head-pose look-down (strictly SEPARATE from eye gaze!).
    head_down_flags = [
        bool(
            r.get("head_pose") is not None
            and (
                float(r["head_pose"]["pitch_deg"]) <= head_pitch_abs
                or (float(r["head_pose"]["pitch_deg"]) - median_pitch) <= head_rel_drop
            )
        )
        for r in frame_rows
    ]
    for s_i, e_i in _runs(head_down_flags, min_len=head_min_f):
        min_p = min(float(frame_rows[k]["head_pose"]["pitch_deg"]) for k in range(s_i, e_i))
        # Check whether mouth is mostly closed near start/pause -> possible_pre_take_prep.
        closed_mouth_frac = sum(
            1 for k in range(s_i, e_i)
            if frame_rows[k].get("mar") is not None and float(frame_rows[k]["mar"]) < 0.08
        ) / float(e_i - s_i)
        ev_type = "possible_look_down_head"
        events.append(
            _build_event(
                source_id=source_id, event_id=next_id("HDOWN"), event_type=ev_type,
                rows=frame_rows, s_i=s_i, e_i=e_i,
                confidence=0.72, editorial_severity="CANDIDATE_REVIEW",
                details={
                    "min_pitch_deg": round(min_p, 2),
                    "rush_median_pitch_deg": round(median_pitch, 2),
                    "closed_mouth_ratio": round(closed_mouth_frac, 3),
                    "note": "Head orientation ONLY — does NOT assert eye gaze direction.",
                },
            )
        )
        if closed_mouth_frac >= 0.7 and (s_i <= 35 or (e_i - s_i) >= 12):
            events.append(
                _build_event(
                    source_id=source_id, event_id=next_id("PREP"), event_type="possible_pre_take_prep",
                    rows=frame_rows, s_i=s_i, e_i=e_i,
                    confidence=0.55, editorial_severity="CANDIDATE_REVIEW",
                    details={"min_pitch_deg": round(min_p, 2), "closed_mouth_ratio": round(closed_mouth_frac, 3), "note": "Visual posture candidate only (independent of speech text)."},
                )
            )

    # 3. Eye-gaze look-down (ONLY when eye_gaze_status == ASSESSED; never fabricated from head pose!).
    gaze_down_flags = [
        bool(
            r["gaze"]["eye_gaze_status"] == "ASSESSED"
            and r["gaze"].get("eye_gaze_vertical_ratio") is not None
            and float(r["gaze"]["eye_gaze_vertical_ratio"]) >= gaze_thr
        )
        for r in frame_rows
    ]
    for s_i, e_i in _runs(gaze_down_flags, min_len=gaze_min_f):
        max_r = max(float(frame_rows[k]["gaze"]["eye_gaze_vertical_ratio"]) for k in range(s_i, e_i))
        events.append(
            _build_event(
                source_id=source_id, event_id=next_id("GDOWN"), event_type="possible_look_down_gaze",
                rows=frame_rows, s_i=s_i, e_i=e_i,
                confidence=0.55, editorial_severity="CANDIDATE_REVIEW",
                details={"max_iris_vertical_ratio": round(max_r, 4), "note": "Eye-ROI assessed without severe glare/occlusion."},
            )
        )

    # 4. Face out of frame or clipping border.
    face_oof_flags = []
    for r in frame_rows:
        if not r.get("face_detected"):
            face_oof_flags.append(True)
            continue
        x0, y0, x1, y1 = r["face_bbox_norm"]
        face_oof_flags.append(x0 <= edge_margin or y0 <= edge_margin or x1 >= 1.0 - edge_margin or y1 >= 1.0 - edge_margin)
    for s_i, e_i in _runs(face_oof_flags, min_len=2):
        missing_n = sum(1 for k in range(s_i, e_i) if not frame_rows[k].get("face_detected"))
        events.append(
            _build_event(
                source_id=source_id, event_id=next_id("FOOF"), event_type="face_out_of_frame",
                rows=frame_rows, s_i=s_i, e_i=e_i,
                confidence=0.85 if missing_n == (e_i - s_i) else 0.7,
                editorial_severity="CANDIDATE_REVIEW",
                details={"missing_face_frames": missing_n, "total_frames": e_i - s_i},
            )
        )

    # 5. Hand gesture motion.
    hand_flags = [
        bool(r.get("hand_max_velocity_norm") is not None and float(r["hand_max_velocity_norm"]) >= hand_vel_thr)
        for r in frame_rows
    ]
    for s_i, e_i in _runs(hand_flags, min_len=hand_min_f):
        peak_v = max(float(frame_rows[k]["hand_max_velocity_norm"]) for k in range(s_i, e_i))
        events.append(
            _build_event(
                source_id=source_id, event_id=next_id("HAND"), event_type="hand_gesture_motion",
                rows=frame_rows, s_i=s_i, e_i=e_i,
                confidence=0.75, editorial_severity="INFORMATIONAL",
                details={"peak_hand_velocity_norm": round(peak_v, 4)},
            )
        )

    # 6. Visual stillness / pause.
    still_flags = [
        bool(
            r["quality"].get("frame_motion_mad") is not None
            and float(r["quality"]["frame_motion_mad"]) <= pause_mad_max
            and (r.get("hand_max_velocity_norm") or 0.0) < 0.015
        )
        for r in frame_rows
    ]
    for s_i, e_i in _runs(still_flags, min_len=pause_min_f):
        avg_mad = sum(float(frame_rows[k]["quality"]["frame_motion_mad"]) for k in range(s_i, e_i)) / (e_i - s_i)
        events.append(
            _build_event(
                source_id=source_id, event_id=next_id("STILL"), event_type="visual_pause_stillness",
                rows=frame_rows, s_i=s_i, e_i=e_i,
                confidence=0.7, editorial_severity="INFORMATIONAL",
                details={"mean_frame_mad": round(avg_mad, 3)},
            )
        )

    # 7. Independent camera shake/pan (ONLY from SOLVED RANSAC background flow!).
    cam_shake_flags = [
        bool(
            r["camera"]["camera_motion_status"] == "SOLVED"
            and (
                abs(float(r["camera"]["translation_mag_px"] or 0.0)) >= shake_px
                or abs(float(r["camera"]["rotation_deg"] or 0.0)) >= shake_deg
            )
        )
        for r in frame_rows
    ]
    for s_i, e_i in _runs(cam_shake_flags, min_len=2):
        max_px = max(float(frame_rows[k]["camera"]["translation_mag_px"]) for k in range(s_i, e_i))
        max_deg = max(abs(float(frame_rows[k]["camera"]["rotation_deg"])) for k in range(s_i, e_i))
        events.append(
            _build_event(
                source_id=source_id, event_id=next_id("CAM"), event_type="camera_shake_or_pan",
                rows=frame_rows, s_i=s_i, e_i=e_i,
                confidence=0.75, editorial_severity="CANDIDATE_REVIEW",
                details={"max_translation_px": round(max_px, 3), "max_abs_rotation_deg": round(max_deg, 4), "solver": "masked_bg_fblk_ransac"},
            )
        )

    # 8. Camera motion UNKNOWN windows (low texture / insufficient background tracks).
    cam_unk_flags = [r["camera"]["camera_motion_status"] == "UNKNOWN" and r["frame_index"] > 0 for r in frame_rows]
    for s_i, e_i in _runs(cam_unk_flags, min_len=10):
        reasons = sorted({str(frame_rows[k]["camera"].get("reason")) for k in range(s_i, e_i)})
        events.append(
            _build_event(
                source_id=source_id, event_id=next_id("CAMUNK"), event_type="camera_motion_unknown_window",
                rows=frame_rows, s_i=s_i, e_i=e_i,
                confidence=None, editorial_severity="UNCERTAINTY_FLAG",
                details={"reasons": reasons},
            )
        )

    # 9. Blur / defocus drop relative to rush face sharpness median.
    if median_face_sharp is not None and median_face_sharp > 0:
        blur_flags = [
            bool(
                r["quality"].get("sharpness_face_laplacian") is not None
                and float(r["quality"]["sharpness_face_laplacian"]) < median_face_sharp * blur_ratio
            )
            for r in frame_rows
        ]
        for s_i, e_i in _runs(blur_flags, min_len=blur_min_f):
            min_s = min(float(frame_rows[k]["quality"]["sharpness_face_laplacian"]) for k in range(s_i, e_i))
            events.append(
                _build_event(
                    source_id=source_id, event_id=next_id("BLUR"), event_type="blur_or_defocus_drop",
                    rows=frame_rows, s_i=s_i, e_i=e_i,
                    confidence=0.68, editorial_severity="CANDIDATE_REVIEW",
                    details={"min_face_sharpness": round(min_s, 2), "rush_median_face_sharpness": round(median_face_sharp, 2), "basis": "PROXY_8BIT"},
                )
            )

    events.sort(key=lambda e: (e["start_frame"], e["end_frame_exclusive"], e["event_id"]))
    return events
