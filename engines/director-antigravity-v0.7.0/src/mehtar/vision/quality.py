"""Frame-level visual quality metrics (explicitly tagged as 8-bit proxy estimates)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def compute_frame_quality(
    bgr_frame: np.ndarray,
    prev_gray: np.ndarray | None,
    face_bbox_norm: tuple[float, float, float, float] | None,
    person_boxes_norm: list[tuple[float, float, float, float]],
    lower_zone_y: tuple[float, float] = (0.66, 0.96),
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute luma, saturation, sharpness, clipping-risk, motion, and safe-zone metrics.

    Returns (metrics_dict, curr_gray).
    """
    h, w = bgr_frame.shape[:2]
    ycrcb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0]
    hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

    # Full-frame and face-ROI Laplacian sharpness variance.
    sharp_full = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharp_face: float | None = None
    if face_bbox_norm is not None:
        fx0 = max(0, int(face_bbox_norm[0] * w))
        fy0 = max(0, int(face_bbox_norm[1] * h))
        fx1 = min(w, int(face_bbox_norm[2] * w))
        fy1 = min(h, int(face_bbox_norm[3] * h))
        if fx1 - fx0 >= 12 and fy1 - fy0 >= 12:
            sharp_face = round(float(cv2.Laplacian(gray[fy0:fy1, fx0:fx1], cv2.CV_64F).var()), 2)

    # Inter-frame mean absolute pixel difference (0..255).
    motion_score = None
    if prev_gray is not None:
        motion_score = round(float(np.mean(cv2.absdiff(gray, prev_gray))), 3)

    # Shadow and highlight clipping-risk proxies (8-bit proxy only, NOT 4K superwhite proof).
    total_px = float(y.size)
    shadow_clip_ratio = float(np.count_nonzero(y <= 16)) / total_px
    high_235_ratio = float(np.count_nonzero(y >= 235)) / total_px
    high_250_ratio = float(np.count_nonzero(y >= 250)) / total_px

    # Safe text zone occupancy in lower third (e.g., y in [0.66, 0.96]) by face/hands.
    face_in_lower_text = False
    if face_bbox_norm is not None and face_bbox_norm[3] > lower_zone_y[0]:
        face_in_lower_text = True
    hands_in_lower_text = any(b[3] > lower_zone_y[0] and b[1] < lower_zone_y[1] for b in person_boxes_norm[1:])

    return (
        {
            "luma_mean": round(float(np.mean(y)), 2),
            "luma_std": round(float(np.std(y)), 2),
            "luma_p5": round(float(np.percentile(y, 5)), 1),
            "luma_p50": round(float(np.percentile(y, 50)), 1),
            "luma_p95": round(float(np.percentile(y, 95)), 1),
            "sat_mean": round(float(np.mean(sat)), 2),
            "sat_p95": round(float(np.percentile(sat, 95)), 1),
            "sharpness_full_laplacian": round(sharp_full, 2),
            "sharpness_face_laplacian": sharp_face,
            "frame_motion_mad": motion_score,
            "shadow_clip_le16_ratio": round(shadow_clip_ratio, 4),
            "highlight_ge235_ratio_proxy": round(high_235_ratio, 4),
            "highlight_ge250_ratio_proxy": round(high_250_ratio, 4),
            "face_overlaps_lower_text_zone": face_in_lower_text,
            "hands_or_body_overlap_lower_text_zone": hands_in_lower_text,
            "quality_basis": "PROXY_8BIT_ESTIMATE_NOT_4K_SUPERWHITE_RECOVERY",
        },
        gray,
    )
