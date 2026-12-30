"""Observational analysis overlay renderer (read-only diagnostic evidence PNGs)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def render_analysis_overlay(
    bgr_frame: np.ndarray,
    frame_record: dict[str, Any],
    flow_vectors: list[list[float]],
    out_path: Path,
    event_label: str = "SAMPLE",
) -> str:
    """Draw non-destructive diagnostic overlay (stamped observational-only)."""
    img = bgr_frame.copy()
    h, w = img.shape[:2]

    # Top disclaimer banner.
    cv2.rectangle(img, (0, 0), (w, 46), (18, 22, 30), -1)
    cv2.putText(
        img,
        "OBSERVATIONAL ANALYSIS ONLY - NO TRACKER APPLIED",
        (12, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (190, 233, 255),
        1,
        cv2.LINE_AA,
    )
    meta_txt = f"{frame_record['source_id']} f{frame_record['frame_index']:04d} t={frame_record['time_sec']:.2f}s [{event_label}]"
    cv2.putText(img, meta_txt, (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 248, 237), 1, cv2.LINE_AA)

    # Safe lower text zone guide (subtle dashed-like border).
    zy0, zy1 = int(0.66 * h), int(0.96 * h)
    cv2.rectangle(img, (16, zy0), (w - 16, zy1), (217, 199, 250), 1)

    # Background flow vectors (cyan/green).
    for x0, y0, x1, y1 in flow_vectors[:40]:
        cv2.arrowedLine(
            img,
            (int(x0), int(y0)),
            (int(x0 + (x1 - x0) * 3.0), int(y0 + (y1 - y0) * 3.0)),
            (130, 255, 160),
            1,
            tipLength=0.3,
        )

    # Face bbox + eye boxes + head pose axes.
    if frame_record.get("face_detected") and frame_record.get("face_bbox_norm"):
        x0, y0, x1, y1 = frame_record["face_bbox_norm"]
        cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (248, 200, 220), 2)
        hp = frame_record.get("head_pose")
        if hp is not None:
            cx, cy = int(0.5 * (x0 + x1) * w), int(0.45 * (y0 + y1) * h)
            yaw_r = math.radians(float(hp["yaw_deg"]))
            pitch_r = math.radians(float(hp["pitch_deg"]))
            len_px = 55
            ax = int(cx + len_px * math.sin(yaw_r))
            ay = int(cy - len_px * math.sin(pitch_r))
            cv2.arrowedLine(img, (cx, cy), (ax, ay), (120, 200, 255), 2, tipLength=0.25)

    for side in ("left", "right"):
        ebox = (frame_record.get("glare") or {}).get(side, {}).get("box")
        if ebox:
            g_stat = frame_record["gaze"]["eye_gaze_status"]
            color = (90, 140, 255) if g_stat == "UNKNOWN" else (120, 230, 140)
            cv2.rectangle(img, (ebox[0], ebox[1]), (ebox[2], ebox[3]), color, 1)

    for hb in frame_record.get("hand_bboxes_norm") or []:
        cv2.rectangle(img, (int(hb[0] * w), int(hb[1] * h)), (int(hb[2] * w), int(hb[3] * h)), (120, 220, 255), 1)

    # Bottom status bar.
    cv2.rectangle(img, (0, h - 54), (w, h), (18, 22, 30), -1)
    hp = frame_record.get("head_pose") or {}
    g = frame_record.get("gaze") or {}
    cam = frame_record.get("camera") or {}
    line1 = f"Head P/Y/R: {hp.get('pitch_deg','NA')}/{hp.get('yaw_deg','NA')}/{hp.get('roll_deg','NA')}  Gaze: {g.get('eye_gaze_status','NA')}  EAR: {frame_record.get('ear_mean','NA')}"
    line2 = f"Cam: {cam.get('camera_motion_status','NA')} (inl={cam.get('inlier_count',0)}, tex={cam.get('bg_texture_laplacian',0)})  Glare: {(frame_record.get('glare') or {}).get('max_glare_ratio','NA')}"
    cv2.putText(img, line1, (10, h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 248, 237), 1, cv2.LINE_AA)
    cv2.putText(img, line2, (10, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (191, 233, 255), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    return str(out_path.resolve())
