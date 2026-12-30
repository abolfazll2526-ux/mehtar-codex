"""Independent camera motion estimation via masked background optical flow + RANSAC.

Person regions (face + pose/torso + hands) are explicitly masked out before tracking
Shi-Tomasi corners on static background pixels. If background texture or RANSAC
inliers are insufficient, returns `camera_motion_status = "UNKNOWN"` rather than
mistaking presenter movement for camera shake/pan.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def build_background_mask(
    height: int,
    width: int,
    person_boxes_norm: list[tuple[float, float, float, float]],
    dilate_px: int = 24,
) -> np.ndarray:
    """Return uint8 mask where 255 = static background, 0 = excluded person region."""
    mask = np.full((height, width), 255, dtype=np.uint8)
    for x0, y0, x1, y1 in person_boxes_norm:
        ix0 = max(0, int(math.floor(x0 * width)) - dilate_px)
        iy0 = max(0, int(math.floor(y0 * height)) - dilate_px)
        ix1 = min(width, int(math.ceil(x1 * width)) + dilate_px)
        iy1 = min(height, int(math.ceil(y1 * height)) + dilate_px)
        if ix1 > ix0 and iy1 > iy0:
            mask[iy0:iy1, ix0:ix1] = 0
    return mask


def estimate_camera_motion(
    prev_gray: np.ndarray | None,
    curr_gray: np.ndarray,
    bg_mask: np.ndarray,
    cfg_flow: dict[str, Any],
    return_vectors: bool = False,
) -> dict[str, Any]:
    """Solve background camera motion (dx, dy, rotation, scale) with FB-LK + RANSAC."""
    bg_px = bg_mask > 0
    bg_frac = float(np.count_nonzero(bg_px)) / float(bg_mask.size) if bg_mask.size else 0.0
    lap = cv2.Laplacian(curr_gray, cv2.CV_64F)
    bg_lap_var = float(np.var(lap[bg_px])) if np.any(bg_px) else 0.0
    min_lap = float(cfg_flow.get("min_bg_laplacian_var", 12.0))
    low_texture = bg_lap_var < min_lap

    if prev_gray is None:
        return {
            "camera_motion_status": "UNKNOWN",
            "reason": "first_frame_no_prev",
            "bg_area_ratio": round(bg_frac, 4),
            "bg_texture_laplacian": round(bg_lap_var, 2),
            "low_texture": low_texture,
            "bg_keypoints": 0,
            "inlier_count": 0,
            "inlier_ratio": None,
            "dx_px": None,
            "dy_px": None,
            "translation_mag_px": None,
            "rotation_deg": None,
            "scale": None,
            "reproj_error_px": None,
            "vectors": [],
        }

    max_corners = int(cfg_flow.get("max_corners", 180))
    quality_level = float(cfg_flow.get("quality_level", 0.015))
    min_dist = float(cfg_flow.get("min_distance_px", 12))
    fb_max = float(cfg_flow.get("fb_error_max_px", 1.5))
    ransac_thr = float(cfg_flow.get("ransac_reproj_threshold_px", 2.5))
    min_kp = int(cfg_flow.get("min_bg_keypoints", 15))
    min_inliers = int(cfg_flow.get("min_inliers", 10))
    min_inlier_ratio = float(cfg_flow.get("min_inlier_ratio", 0.55))

    p0 = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_dist,
        mask=bg_mask,
        blockSize=7,
    )
    if p0 is None or len(p0) < min_kp:
        return {
            "camera_motion_status": "UNKNOWN",
            "reason": "insufficient_background_keypoints",
            "bg_area_ratio": round(bg_frac, 4),
            "bg_texture_laplacian": round(bg_lap_var, 2),
            "low_texture": True if bg_lap_var < min_lap else low_texture,
            "bg_keypoints": 0 if p0 is None else int(len(p0)),
            "inlier_count": 0,
            "inlier_ratio": None,
            "dx_px": None,
            "dy_px": None,
            "translation_mag_px": None,
            "rotation_deg": None,
            "scale": None,
            "reproj_error_px": None,
            "vectors": [],
        }

    lk_params = {
        "winSize": (21, 21),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    }
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, **lk_params)
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, **lk_params)
    fb_err = np.linalg.norm(p0 - p0r, axis=2).reshape(-1)
    good = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err <= fb_max)

    pts0 = p0[good].reshape(-1, 2)
    pts1 = p1[good].reshape(-1, 2)
    if len(pts0) < min_inliers:
        return {
            "camera_motion_status": "UNKNOWN",
            "reason": "insufficient_fb_consistent_tracks",
            "bg_area_ratio": round(bg_frac, 4),
            "bg_texture_laplacian": round(bg_lap_var, 2),
            "low_texture": low_texture,
            "bg_keypoints": int(len(p0)),
            "inlier_count": int(len(pts0)),
            "inlier_ratio": None,
            "dx_px": None,
            "dy_px": None,
            "translation_mag_px": None,
            "rotation_deg": None,
            "scale": None,
            "reproj_error_px": None,
            "vectors": [],
        }

    mat, inliers = cv2.estimateAffinePartial2D(
        pts0,
        pts1,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thr,
        maxIters=2000,
        confidence=0.99,
    )
    if mat is None or inliers is None:
        return {
            "camera_motion_status": "UNKNOWN",
            "reason": "ransac_solve_failed",
            "bg_area_ratio": round(bg_frac, 4),
            "bg_texture_laplacian": round(bg_lap_var, 2),
            "low_texture": low_texture,
            "bg_keypoints": int(len(p0)),
            "inlier_count": 0,
            "inlier_ratio": 0.0,
            "dx_px": None,
            "dy_px": None,
            "translation_mag_px": None,
            "rotation_deg": None,
            "scale": None,
            "reproj_error_px": None,
            "vectors": [],
        }

    inl_mask = inliers.reshape(-1) == 1
    n_inl = int(np.count_nonzero(inl_mask))
    inl_ratio = n_inl / float(len(pts0))
    if n_inl < min_inliers or inl_ratio < min_inlier_ratio or low_texture:
        reason = (
            "low_texture_background"
            if low_texture
            else "low_ransac_inlier_support"
        )
        return {
            "camera_motion_status": "UNKNOWN",
            "reason": reason,
            "bg_area_ratio": round(bg_frac, 4),
            "bg_texture_laplacian": round(bg_lap_var, 2),
            "low_texture": low_texture,
            "bg_keypoints": int(len(p0)),
            "inlier_count": n_inl,
            "inlier_ratio": round(inl_ratio, 4),
            "dx_px": None,
            "dy_px": None,
            "translation_mag_px": None,
            "rotation_deg": None,
            "scale": None,
            "reproj_error_px": None,
            "vectors": [],
        }

    # Reprojection error on inliers.
    in0 = pts0[inl_mask]
    in1 = pts1[inl_mask]
    pred = (in0 @ mat[:, :2].T) + mat[:, 2]
    reproj_err = float(np.mean(np.linalg.norm(pred - in1, axis=1)))

    dx = float(mat[0, 2])
    dy = float(mat[1, 2])
    scale = float(math.hypot(mat[0, 0], mat[1, 0]))
    rot_deg = float(math.degrees(math.atan2(mat[1, 0], mat[0, 0])))
    mag = float(math.hypot(dx, dy))

    vectors = []
    if return_vectors:
        for (x0, y0), (x1, y1) in zip(in0[:40], in1[:40]):
            vectors.append([round(float(x0), 1), round(float(y0), 1), round(float(x1), 1), round(float(y1), 1)])

    return {
        "camera_motion_status": "SOLVED",
        "reason": None,
        "bg_area_ratio": round(bg_frac, 4),
        "bg_texture_laplacian": round(bg_lap_var, 2),
        "low_texture": low_texture,
        "bg_keypoints": int(len(p0)),
        "inlier_count": n_inl,
        "inlier_ratio": round(inl_ratio, 4),
        "dx_px": round(dx, 3),
        "dy_px": round(dy, 3),
        "translation_mag_px": round(mag, 3),
        "rotation_deg": round(rot_deg, 4),
        "scale": round(scale, 5),
        "reproj_error_px": round(reproj_err, 4),
        "vectors": vectors,
    }
