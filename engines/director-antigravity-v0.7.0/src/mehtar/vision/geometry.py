"""Head pose, eye/mouth ratios, iris gaze separation, and glasses-glare uncertainty metrics."""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np

# MediaPipe 478-point canonical eye/mouth/iris indices.
LEFT_EYE_EAR = (33, 160, 158, 133, 153, 144)    # p1, p2, p3, p4, p5, p6
RIGHT_EYE_EAR = (362, 385, 387, 263, 373, 380)
LEFT_EYE_POLY = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
RIGHT_EYE_POLY = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)
LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473
LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 159, 145
RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 386, 374
LEFT_EYE_OUTER, LEFT_EYE_INNER = 33, 133
RIGHT_EYE_INNER, RIGHT_EYE_OUTER = 362, 263

MOUTH_TOP, MOUTH_BOTTOM = 13, 14
MOUTH_LEFT, MOUTH_RIGHT = 61, 291
LEFT_BROW_MID, RIGHT_BROW_MID = 105, 334


def _dist2d(a: Any, b: Any, w: int, h: int) -> float:
    return math.hypot((a.x - b.x) * w, (a.y - b.y) * h)


def compute_ear(landmarks: Sequence[Any], indices: tuple[int, int, int, int, int, int], w: int, h: int) -> float:
    p1, p2, p3, p4, p5, p6 = (landmarks[i] for i in indices)
    horiz = _dist2d(p1, p4, w, h)
    if horiz <= 1e-6:
        return 0.0
    vert = _dist2d(p2, p6, w, h) + _dist2d(p3, p5, w, h)
    return round(vert / (2.0 * horiz), 4)


def compute_mar(landmarks: Sequence[Any], w: int, h: int) -> float:
    horiz = _dist2d(landmarks[MOUTH_LEFT], landmarks[MOUTH_RIGHT], w, h)
    if horiz <= 1e-6:
        return 0.0
    vert = _dist2d(landmarks[MOUTH_TOP], landmarks[MOUTH_BOTTOM], w, h)
    return round(vert / horiz, 4)


def rotation_matrix_to_head_pose_deg(mat4x4: np.ndarray) -> dict[str, float]:
    """Convert MediaPipe 4x4 facial transformation matrix to Pitch/Yaw/Roll (degrees).

    Sign convention (camera looking along -Z in OpenGL face coordinates):
    - `pitch_deg` < 0 means chin tilted DOWN; > 0 means chin tilted UP.
    - `yaw_deg` < 0 / > 0 means head turned left/right.
    - `roll_deg` measures head tilt sideways.
    """
    r = np.asarray(mat4x4, dtype=np.float64)[:3, :3]
    # Orthonormalize via SVD to guard against mild scale factor in matrix.
    u, _, vt = np.linalg.svd(r)
    r_ortho = u @ vt
    sy = math.sqrt(r_ortho[0, 0] * r_ortho[0, 0] + r_ortho[1, 0] * r_ortho[1, 0])
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(r_ortho[2, 1], r_ortho[2, 2])
        yaw = math.atan2(-r_ortho[2, 0], sy)
        roll = math.atan2(r_ortho[1, 0], r_ortho[0, 0])
    else:
        pitch = math.atan2(-r_ortho[1, 2], r_ortho[1, 1])
        yaw = math.atan2(-r_ortho[2, 0], sy)
        roll = 0.0
    # MediaPipe's OpenGL matrix yields positive pitch for chin-DOWN in atan2(R[2,1], R[2,2]).
    # Negate pitch so our documented contract holds: negative pitch_deg = chin DOWN,
    # positive pitch_deg = chin UP (empirically verified on C1517 f0003 vs C1534 f0005).
    return {
        "pitch_deg": round(-math.degrees(pitch), 2),
        "yaw_deg": round(math.degrees(yaw), 2),
        "roll_deg": round(math.degrees(roll), 2),
    }


def _eye_roi_box(landmarks: Sequence[Any], poly_idx: tuple[int, ...], w: int, h: int, pad_ratio: float = 0.45) -> tuple[int, int, int, int] | None:
    xs = [landmarks[i].x * w for i in poly_idx]
    ys = [landmarks[i].y * h for i in poly_idx]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    pw = max(4.0, (x1 - x0) * pad_ratio)
    ph = max(6.0, (y1 - y0) * pad_ratio * 1.6)
    ix0 = max(0, int(math.floor(x0 - pw)))
    iy0 = max(0, int(math.floor(y0 - ph)))
    ix1 = min(w, int(math.ceil(x1 + pw)))
    iy1 = min(h, int(math.ceil(y1 + ph)))
    if ix1 - ix0 < 4 or iy1 - iy0 < 4:
        return None
    return ix0, iy0, ix1, iy1


def measure_eye_glare_and_occlusion(
    bgr_frame: np.ndarray,
    landmarks: Sequence[Any],
    glare_v_min: int = 240,
    glare_s_max: int = 45,
    dark_frame_v_max: int = 55,
) -> dict[str, Any]:
    """Measure specular reflection/glare and dark glasses-frame border ratio in eye ROIs."""
    h, w = bgr_frame.shape[:2]
    hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
    results: dict[str, Any] = {}
    for side, poly in (("left", LEFT_EYE_POLY), ("right", RIGHT_EYE_POLY)):
        box = _eye_roi_box(landmarks, poly, w, h)
        if box is None:
            results[side] = {"box": None, "glare_ratio": None, "dark_border_ratio": None, "red_frame_ratio": None}
            continue
        x0, y0, x1, y1 = box
        roi_hsv = hsv[y0:y1, x0:x1]
        total_px = float(roi_hsv.shape[0] * roi_hsv.shape[1])
        v = roi_hsv[:, :, 2]
        s = roi_hsv[:, :, 1]
        hue = roi_hsv[:, :, 0]
        glare_mask = (v >= glare_v_min) & (s <= glare_s_max)
        dark_mask = v <= dark_frame_v_max
        # Red glasses frame signature in HSV (OpenCV H in [0..179]): red wraps around 0/179.
        red_mask = ((hue <= 12) | (hue >= 165)) & (s >= 70) & (v >= 30) & (v <= 200)
        results[side] = {
            "box": [x0, y0, x1, y1],
            "glare_ratio": round(float(np.count_nonzero(glare_mask)) / total_px, 4),
            "dark_border_ratio": round(float(np.count_nonzero(dark_mask)) / total_px, 4),
            "red_frame_ratio": round(float(np.count_nonzero(red_mask)) / total_px, 4),
        }
    glare_vals = [results[k]["glare_ratio"] for k in ("left", "right") if results[k]["glare_ratio"] is not None]
    red_vals = [results[k]["red_frame_ratio"] for k in ("left", "right") if results[k]["red_frame_ratio"] is not None]
    dark_vals = [results[k]["dark_border_ratio"] for k in ("left", "right") if results[k]["dark_border_ratio"] is not None]
    return {
        "left": results["left"],
        "right": results["right"],
        "max_glare_ratio": max(glare_vals) if glare_vals else None,
        "max_dark_border_ratio": max(dark_vals) if dark_vals else None,
        "max_red_frame_ratio": max(red_vals) if red_vals else None,
    }


def compute_iris_vertical_ratio(landmarks: Sequence[Any]) -> float | None:
    """Compute iris vertical offset ratio inside eyelids (0=top, 1=bottom, ~0.5=center)."""
    if len(landmarks) <= RIGHT_IRIS_CENTER:
        return None
    ratios: list[float] = []
    for iris_i, top_i, bot_i in (
        (LEFT_IRIS_CENTER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM),
        (RIGHT_IRIS_CENTER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM),
    ):
        top_y = landmarks[top_i].y
        bot_y = landmarks[bot_i].y
        span = bot_y - top_y
        if span <= 1e-4:
            continue
        r = (landmarks[iris_i].y - top_y) / span
        ratios.append(max(-0.5, min(1.5, r)))
    if not ratios:
        return None
    return round(float(sum(ratios) / len(ratios)), 4)


def assess_eye_gaze_strict(
    *,
    head_pose: dict[str, float] | None,
    ear_mean: float | None,
    iris_vertical_ratio: float | None,
    glare_info: dict[str, Any],
    blendshapes: dict[str, float],
    cfg_gaze: dict[str, Any],
) -> dict[str, Any]:
    """Strictly separate eye gaze from head pose; emit UNKNOWN on glare/occlusion/uncertainty."""
    reasons: list[str] = []
    glare_thr = float(cfg_gaze.get("glare_unknown_ratio", 0.04))
    ear_closed = float(cfg_gaze.get("ear_closed_threshold", 0.19))
    max_yaw = float(cfg_gaze.get("max_reliable_head_abs_yaw_deg", 28.0))
    max_pitch = float(cfg_gaze.get("max_reliable_head_abs_pitch_deg", 22.0))
    dark_thr = float(cfg_gaze.get("dark_frame_unknown_ratio", 0.32))

    max_glare = glare_info.get("max_glare_ratio")
    max_dark = glare_info.get("max_dark_border_ratio")
    max_red = glare_info.get("max_red_frame_ratio")

    if iris_vertical_ratio is None:
        reasons.append("iris_landmarks_missing")
    if ear_mean is None or ear_mean < ear_closed:
        reasons.append("eye_closed_or_blink")
    if max_glare is not None and max_glare >= glare_thr:
        reasons.append(f"glasses_glare:{max_glare:.3f}")
    if max_dark is not None and max_dark >= dark_thr:
        reasons.append(f"dark_frame_or_shadow_occlusion:{max_dark:.3f}")
    if head_pose is not None:
        if abs(head_pose["yaw_deg"]) > max_yaw:
            reasons.append(f"extreme_head_yaw:{head_pose['yaw_deg']}")
        if abs(head_pose["pitch_deg"]) > max_pitch:
            reasons.append(f"extreme_head_pitch:{head_pose['pitch_deg']}")

    look_down_bs = None
    if "eyeLookDownLeft" in blendshapes and "eyeLookDownRight" in blendshapes:
        look_down_bs = round(0.5 * (blendshapes["eyeLookDownLeft"] + blendshapes["eyeLookDownRight"]), 4)

    # Presence of red glasses frame elevates uncertainty even if glare is modest.
    glasses_suspected = (max_red is not None and max_red >= 0.025) or (max_glare is not None and max_glare >= 0.015)

    if reasons:
        return {
            "eye_gaze_status": "UNKNOWN",
            "eye_gaze_vertical_ratio": None,
            "eye_look_down_blendshape": look_down_bs,
            "glasses_suspected": bool(glasses_suspected),
            "unknown_reasons": reasons,
            "confidence": None,
        }

    return {
        "eye_gaze_status": "ASSESSED",
        "eye_gaze_vertical_ratio": iris_vertical_ratio,
        "eye_look_down_blendshape": look_down_bs,
        "glasses_suspected": bool(glasses_suspected),
        "unknown_reasons": [],
        "confidence": round(0.55 if glasses_suspected else 0.78, 2),
    }


def extract_face_bbox_norm(landmarks: Sequence[Any]) -> tuple[float, float, float, float]:
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    return (
        round(max(0.0, min(xs)), 4),
        round(max(0.0, min(ys)), 4),
        round(min(1.0, max(xs)), 4),
        round(min(1.0, max(ys)), 4),
    )
