"""Phase 3 Observational Performance Vision pipeline (v0.3.0, CPU-only).

Runs completely independently of speech text confirmation. Preserves exact frame
indices and PTS from Phase 1 `frame_maps/`. Never applies cuts, Eye Tracking, or
3D Camera Tracking onto Shin output, and performs ZERO human identity recognition.
"""

from __future__ import annotations

import csv
import json
import math
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import yaml

from ..benchmark import collect_host_profile, read_proc_rss_mb
from ..hashing import sha256_file
from . import PHASE3_VERSION
from .camera_flow import build_background_mask, estimate_camera_motion
from .evaluator import evaluate_vision_human_csv
from .events import detect_vision_events
from .geometry import (
    LEFT_EYE_EAR,
    RIGHT_EYE_EAR,
    assess_eye_gaze_strict,
    compute_ear,
    compute_iris_vertical_ratio,
    compute_mar,
    extract_face_bbox_norm,
    measure_eye_glare_and_occlusion,
    rotation_matrix_to_head_pose_deg,
)
from .overlay import render_analysis_overlay
from .quality import compute_frame_quality


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)


def _load_frame_map_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _create_landmarkers(cfg: dict[str, Any], repo_root: Path):
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    mdir = repo_root / cfg["models"]["dir"]
    face_opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(mdir / cfg["models"]["face_landmarker"])),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    hand_opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(mdir / cfg["models"]["hand_landmarker"])),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(mdir / cfg["models"]["pose_landmarker"])),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    return (
        mp,
        vision.FaceLandmarker.create_from_options(face_opts),
        vision.HandLandmarker.create_from_options(hand_opts),
        vision.PoseLandmarker.create_from_options(pose_opts),
    )


def _eval_frac_str(s: str | None) -> float:
    if not s:
        return 0.0
    if "/" in s:
        a, b = s.split("/", 1)
        return float(a) / float(b)
    return float(s)


def _mean_or_none(vals: list[float]) -> float | None:
    return round(float(np.mean(vals)), 4) if vals else None


def _p_or_none(vals: list[float], pct: float) -> float | None:
    return round(float(np.percentile(vals, pct)), 4) if vals else None


def run_phase3_vision_pipeline(
    manifest_path: Path,
    config_path: Path,
    out_dir: Path,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    root = repo_root or Path(__file__).resolve().parents[3]
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    # Strict observational-only guardrails.
    for forbidden in ("apply_eye_tracker_to_edit", "apply_3d_camera_tracker_to_edit", "perform_identity_recognition"):
        if cfg.get(forbidden):
            raise ValueError(f"Phase 3 policy forbids {forbidden}=true (observational analysis only).")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = manifest["sources"]
    for s in sources:
        if sha256_file(Path(s["path"])) != s["sha256"]:
            raise RuntimeError(f"Source SHA256 drift detected before Phase 3 for {s['source_id']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    lm_dir = out_dir / "landmarks"
    ev_dir = out_dir / "evidence"
    lm_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    mp, face_lm, hand_lm, pose_lm = _create_landmarkers(cfg, root)
    gaze_cfg = cfg["gaze_and_glasses"]
    flow_cfg = cfg["camera_flow"]
    ev_cfg = cfg["events"]
    lower_zone = (float(ev_cfg["lower_text_zone_y_min"]), float(ev_cfg["lower_text_zone_y_max"]))

    all_events: list[dict[str, Any]] = []
    perf_by_src: dict[str, Any] = {}
    qual_by_src: dict[str, Any] = {}
    unc_by_src: dict[str, Any] = {}
    bench_by_src: dict[str, Any] = {}
    series_by_src: dict[str, dict[str, list]] = {}
    overlay_records: list[dict[str, Any]] = []
    total_wall = 0.0
    total_frames = 0

    try:
        for s in sources:
            sid = s["source_id"]
            vid_path = Path(s["path"])
            fm_rows = _load_frame_map_rows(Path(s["frame_map_path"]))
            fps_str = s["probe"]["video"].get("avg_frame_rate") or "25/1"
            t_src0 = time.perf_counter()

            frame_rows: list[dict[str, Any]] = []
            prev_gray: np.ndarray | None = None
            prev_hand_centers: list[tuple[float, float]] = []
            error_count = 0

            # Keep small dict of BGR frames only for later overlay rendering? Better: re-seek selected overlay frames in pass 2 (saves RAM!).
            lm_out_path = lm_dir / f"{sid}.landmarks.jsonl"
            with av.open(str(vid_path)) as container, lm_out_path.open("w", encoding="utf-8") as lm_fh:
                for idx, av_frame in enumerate(container.decode(video=0)):
                    fm = fm_rows[idx] if idx < len(fm_rows) else None
                    if fm is None:
                        break
                    rgb = av_frame.to_ndarray(format="rgb24")
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    h, w = bgr.shape[:2]
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

                    # Face detection + landmarks + blendshapes + transform matrix.
                    face_detected = False
                    face_bbox_norm = None
                    head_pose = None
                    ear_l = ear_r = ear_mean = None
                    mar = None
                    iris_v = None
                    glare_info = {"left": {"box": None, "glare_ratio": None, "dark_border_ratio": None, "red_frame_ratio": None},
                                  "right": {"box": None, "glare_ratio": None, "dark_border_ratio": None, "red_frame_ratio": None},
                                  "max_glare_ratio": None, "max_dark_border_ratio": None, "max_red_frame_ratio": None}
                    bs_subset: dict[str, float] = {}
                    person_boxes: list[tuple[float, float, float, float]] = []

                    try:
                        f_res = face_lm.detect(mp_img)
                        if f_res.face_landmarks:
                            lms = f_res.face_landmarks[0]
                            face_detected = True
                            face_bbox_norm = extract_face_bbox_norm(lms)
                            person_boxes.append(face_bbox_norm)
                            ear_l = compute_ear(lms, LEFT_EYE_EAR, w, h)
                            ear_r = compute_ear(lms, RIGHT_EYE_EAR, w, h)
                            ear_mean = round(0.5 * (ear_l + ear_r), 4)
                            mar = compute_mar(lms, w, h)
                            iris_v = compute_iris_vertical_ratio(lms)
                            glare_info = measure_eye_glare_and_occlusion(
                                bgr,
                                lms,
                                glare_v_min=int(gaze_cfg["glare_v_min"]),
                                glare_s_max=int(gaze_cfg["glare_s_max"]),
                                dark_frame_v_max=int(gaze_cfg["dark_frame_v_max"]),
                            )
                            if f_res.facial_transformation_matrixes:
                                head_pose = rotation_matrix_to_head_pose_deg(
                                    np.asarray(f_res.facial_transformation_matrixes[0])
                                )
                            if f_res.face_blendshapes:
                                wanted = {
                                    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
                                    "eyeLookUpLeft", "eyeLookUpRight", "jawOpen", "mouthSmileLeft",
                                    "mouthSmileRight", "browInnerUp", "browDownLeft", "browDownRight",
                                }
                                for cat in f_res.face_blendshapes[0]:
                                    if cat.category_name in wanted:
                                        bs_subset[cat.category_name] = round(float(cat.score), 4)
                    except Exception:
                        error_count += 1

                    # Hands detection + wrist/center motion.
                    hand_bboxes: list[tuple[float, float, float, float]] = []
                    hand_centers: list[tuple[float, float]] = []
                    hand_max_vel: float | None = None
                    try:
                        h_res = hand_lm.detect(mp_img)
                        for hlms in h_res.hand_landmarks or []:
                            xs = [lm.x for lm in hlms]
                            ys = [lm.y for lm in hlms]
                            hb = (round(max(0.0, min(xs)), 4), round(max(0.0, min(ys)), 4), round(min(1.0, max(xs)), 4), round(min(1.0, max(ys)), 4))
                            hand_bboxes.append(hb)
                            person_boxes.append(hb)
                            cx, cy = 0.5 * (hb[0] + hb[2]), 0.5 * (hb[1] + hb[3])
                            hand_centers.append((cx, cy))
                        if hand_centers and prev_hand_centers:
                            vels = [
                                min(math.hypot(cx - px, cy - py) for px, py in prev_hand_centers)
                                for cx, cy in hand_centers
                            ]
                            hand_max_vel = round(max(vels), 4)
                    except Exception:
                        error_count += 1
                    prev_hand_centers = hand_centers

                    # Pose / torso exclusion box + shoulder tilt.
                    shoulder_tilt_deg: float | None = None
                    pose_detected = False
                    try:
                        p_res = pose_lm.detect(mp_img)
                        if p_res.pose_landmarks:
                            plms = p_res.pose_landmarks[0]
                            pose_detected = True
                            vis_pts = [(lm.x, lm.y) for lm in plms if getattr(lm, "visibility", 1.0) >= 0.4]
                            if vis_pts:
                                pxs, pys = [p[0] for p in vis_pts], [p[1] for p in vis_pts]
                                person_boxes.append((
                                    round(max(0.0, min(pxs)), 4),
                                    round(max(0.0, min(pys)), 4),
                                    round(min(1.0, max(pxs)), 4),
                                    round(min(1.0, max(pys)), 4),
                                ))
                            if len(plms) > 12:
                                dx = plms[12].x - plms[11].x
                                dy = plms[12].y - plms[11].y
                                shoulder_tilt_deg = round(math.degrees(math.atan2(dy, dx)), 2)
                    except Exception:
                        error_count += 1

                    gaze_info = assess_eye_gaze_strict(
                        head_pose=head_pose,
                        ear_mean=ear_mean,
                        iris_vertical_ratio=iris_v,
                        glare_info=glare_info,
                        blendshapes=bs_subset,
                        cfg_gaze=gaze_cfg,
                    )

                    quality_info, curr_gray = compute_frame_quality(
                        bgr_frame=bgr,
                        prev_gray=prev_gray,
                        face_bbox_norm=face_bbox_norm,
                        person_boxes_norm=person_boxes,
                        lower_zone_y=lower_zone,
                    )

                    bg_mask = build_background_mask(h, w, person_boxes, dilate_px=24)
                    cam_info = estimate_camera_motion(prev_gray, curr_gray, bg_mask, flow_cfg, return_vectors=False)
                    prev_gray = curr_gray

                    rec = {
                        "source_id": sid,
                        "subject_index": 0 if face_detected or pose_detected else None,
                        "identity_status": "ANONYMOUS_NO_ID_PERFORMED",
                        "frame_index": int(fm["frame_index"]),
                        "pts": int(fm["pts"]),
                        "time_base": fm["time_base"],
                        "fps_rational": fps_str,
                        "time_sec": round(_eval_frac_str(fm["pts_time_sec"]), 6),
                        "frame_dur_sec": round(_eval_frac_str(fm.get("duration_sec")) or 0.04, 6),
                        "face_detected": face_detected,
                        "face_bbox_norm": list(face_bbox_norm) if face_bbox_norm else None,
                        "pose_detected": pose_detected,
                        "shoulder_tilt_deg": shoulder_tilt_deg,
                        "hand_count": len(hand_bboxes),
                        "hand_bboxes_norm": [list(b) for b in hand_bboxes],
                        "hand_max_velocity_norm": hand_max_vel,
                        "head_pose": head_pose,
                        "ear_left": ear_l,
                        "ear_right": ear_r,
                        "ear_mean": ear_mean,
                        "mar": mar,
                        "blendshapes": bs_subset,
                        "glare": glare_info,
                        "gaze": gaze_info,
                        "camera": cam_info,
                        "quality": quality_info,
                    }
                    frame_rows.append(rec)
                    lm_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            src_wall = round(time.perf_counter() - t_src0, 4)
            total_wall += src_wall
            n_f = len(frame_rows)
            total_frames += n_f

            # Events for this rush.
            src_events = detect_vision_events(sid, frame_rows, ev_cfg, flow_cfg)
            all_events.extend(src_events)

            # Select diagnostic overlay frames (first, middle, peak glare, min pitch, max cam motion, peak hand vel).
            chosen: list[tuple[int, str]] = []
            if frame_rows:
                chosen.append((0, "START"))
                chosen.append((n_f // 2, "MIDDLE"))
                glare_cands = [(r["glare"]["max_glare_ratio"] or -1.0, r["frame_index"]) for r in frame_rows]
                chosen.append((max(glare_cands)[1], "PEAK_GLARE"))
                pitch_cands = [(r["head_pose"]["pitch_deg"], r["frame_index"]) for r in frame_rows if r.get("head_pose")]
                if pitch_cands:
                    chosen.append((min(pitch_cands)[1], "MOST_HEAD_DOWN"))
                cam_cands = [(r["camera"]["translation_mag_px"] or -1.0, r["frame_index"]) for r in frame_rows if r["camera"]["camera_motion_status"] == "SOLVED"]
                if cam_cands:
                    chosen.append((max(cam_cands)[1], "MAX_CAM_MOTION"))
                hand_cands = [(r["hand_max_velocity_norm"] or -1.0, r["frame_index"]) for r in frame_rows if r.get("hand_max_velocity_norm") is not None]
                if hand_cands:
                    chosen.append((max(hand_cands)[1], "PEAK_HAND_VEL"))

            # Deduplicate while preserving priority order and cap.
            seen_f: set[int] = set()
            overlay_targets: list[tuple[int, str]] = []
            for fidx, lbl in chosen:
                if fidx not in seen_f and len(overlay_targets) < int(ev_cfg.get("max_overlays_per_source", 6)):
                    seen_f.add(fidx)
                    overlay_targets.append((fidx, lbl))

            # Render selected overlay PNGs with recomputed background flow arrows for exact visual witness.
            target_map = {f: lbl for f, lbl in overlay_targets}
            need_prev = {f - 1 for f in target_map if f > 0}
            saved_grays: dict[int, np.ndarray] = {}
            with av.open(str(vid_path)) as container:
                for idx, av_frame in enumerate(container.decode(video=0)):
                    if idx in need_prev or idx in target_map:
                        bgr = cv2.cvtColor(av_frame.to_ndarray(format="rgb24"), cv2.COLOR_RGB2BGR)
                        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                        if idx in need_prev:
                            saved_grays[idx] = gray
                        if idx in target_map:
                            rec = frame_rows[idx]
                            pboxes = []
                            if rec["face_bbox_norm"]:
                                pboxes.append(tuple(rec["face_bbox_norm"]))
                            for hb in rec["hand_bboxes_norm"]:
                                pboxes.append(tuple(hb))
                            bg_m = build_background_mask(bgr.shape[0], bgr.shape[1], pboxes, dilate_px=24)
                            cam_ov = estimate_camera_motion(saved_grays.get(idx - 1), gray, bg_m, flow_cfg, return_vectors=True)
                            lbl = target_map[idx]
                            out_png = ev_dir / f"{sid}_{lbl}_f{idx:04d}.png"
                            saved = render_analysis_overlay(bgr, rec, cam_ov["vectors"], out_png, event_label=lbl)
                            overlay_records.append(
                                {
                                    "source_id": sid,
                                    "frame_index": idx,
                                    "event_label": lbl,
                                    "png_path": saved,
                                }
                            )
                            saved_grays.pop(idx - 1, None)

            # Aggregate per-rush stats honestly.
            face_det_n = sum(1 for r in frame_rows if r["face_detected"])
            gaze_unk_n = sum(1 for r in frame_rows if r["gaze"]["eye_gaze_status"] == "UNKNOWN")
            glare_hi_n = sum(1 for r in frame_rows if any("glasses_glare" in rs for rs in r["gaze"]["unknown_reasons"]))
            glasses_n = sum(1 for r in frame_rows if r["gaze"]["glasses_suspected"])
            cam_unk_n = sum(1 for r in frame_rows if r["frame_index"] > 0 and r["camera"]["camera_motion_status"] == "UNKNOWN")
            low_tex_n = sum(1 for r in frame_rows if r["camera"]["low_texture"])
            hand_det_n = sum(1 for r in frame_rows if r["hand_count"] > 0)
            pitches = [r["head_pose"]["pitch_deg"] for r in frame_rows if r["head_pose"]]
            yaws = [r["head_pose"]["yaw_deg"] for r in frame_rows if r["head_pose"]]
            rolls = [r["head_pose"]["roll_deg"] for r in frame_rows if r["head_pose"]]
            face_sharps = [r["quality"]["sharpness_face_laplacian"] for r in frame_rows if r["quality"]["sharpness_face_laplacian"] is not None]
            full_sharps = [r["quality"]["sharpness_full_laplacian"] for r in frame_rows]
            lumas = [r["quality"]["luma_mean"] for r in frame_rows]
            sats = [r["quality"]["sat_mean"] for r in frame_rows]
            hi235 = [r["quality"]["highlight_ge235_ratio_proxy"] for r in frame_rows]
            hi250 = [r["quality"]["highlight_ge250_ratio_proxy"] for r in frame_rows]
            sh16 = [r["quality"]["shadow_clip_le16_ratio"] for r in frame_rows]
            cam_mags = [r["camera"]["translation_mag_px"] for r in frame_rows if r["camera"]["camera_motion_status"] == "SOLVED"]

            perf_by_src[sid] = {
                "frame_count": n_f,
                "fps_rational": fps_str,
                "time_base": fm_rows[0]["time_base"],
                "face_detected_frames": face_det_n,
                "face_detected_ratio": round(face_det_n / max(1, n_f), 4),
                "hand_detected_frames": hand_det_n,
                "hand_detected_ratio": round(hand_det_n / max(1, n_f), 4),
                "head_pitch_min_med_max_deg": [round(min(pitches), 2), round(float(np.median(pitches)), 2), round(max(pitches), 2)] if pitches else None,
                "head_yaw_min_med_max_deg": [round(min(yaws), 2), round(float(np.median(yaws)), 2), round(max(yaws), 2)] if yaws else None,
                "head_roll_min_med_max_deg": [round(min(rolls), 2), round(float(np.median(rolls)), 2), round(max(rolls), 2)] if rolls else None,
                "camera_solved_mean_px": _mean_or_none(cam_mags),
                "camera_solved_max_px": round(max(cam_mags), 3) if cam_mags else None,
                "landmarks_jsonl": str(lm_out_path.resolve()),
                "event_count": len(src_events),
                "blink_normal_count": sum(1 for e in src_events if e["event_type"] == "blink_normal"),
            }
            qual_by_src[sid] = {
                "quality_basis": "PROXY_8BIT_ESTIMATE_NOT_4K_SUPERWHITE_RECOVERY",
                "luma_mean": _mean_or_none(lumas),
                "sat_mean": _mean_or_none(sats),
                "sharpness_full_median": _p_or_none(full_sharps, 50),
                "sharpness_face_median": _p_or_none(face_sharps, 50),
                "shadow_clip_le16_mean_ratio": _mean_or_none(sh16),
                "highlight_ge235_mean_ratio_proxy": _mean_or_none(hi235),
                "highlight_ge235_max_ratio_proxy": round(max(hi235), 4) if hi235 else None,
                "highlight_ge250_mean_ratio_proxy": _mean_or_none(hi250),
                "face_lower_text_zone_overlap_ratio": round(sum(1 for r in frame_rows if r["quality"]["face_overlaps_lower_text_zone"]) / max(1, n_f), 4),
                "hands_lower_text_zone_overlap_ratio": round(sum(1 for r in frame_rows if r["quality"]["hands_or_body_overlap_lower_text_zone"]) / max(1, n_f), 4),
            }
            unc_by_src[sid] = {
                "error_count": error_count,
                "face_missing_ratio": round((n_f - face_det_n) / max(1, n_f), 4),
                "glasses_suspected_ratio": round(glasses_n / max(1, n_f), 4),
                "eye_glare_triggered_ratio": round(glare_hi_n / max(1, n_f), 4),
                "eye_gaze_unknown_ratio": round(gaze_unk_n / max(1, n_f), 4),
                "camera_motion_unknown_ratio": round(cam_unk_n / max(1, n_f - 1), 4),
                "background_low_texture_ratio": round(low_tex_n / max(1, n_f), 4),
            }
            bench_by_src[sid] = {
                "wall_sec": src_wall,
                "frames": n_f,
                "throughput_fps": round(n_f / max(1e-6, src_wall), 2),
                "peak_rss_mb": _peak_rss_mb(),
            }
            series_by_src[sid] = {
                "pitch": [r["head_pose"]["pitch_deg"] if r["head_pose"] else None for r in frame_rows],
                "yaw": [r["head_pose"]["yaw_deg"] if r["head_pose"] else None for r in frame_rows],
                "roll": [r["head_pose"]["roll_deg"] if r["head_pose"] else None for r in frame_rows],
                "glare_pct": [round((r["glare"]["max_glare_ratio"] or 0.0) * 100.0, 2) for r in frame_rows],
                "hi235_pct": [round(r["quality"]["highlight_ge235_ratio_proxy"] * 100.0, 2) for r in frame_rows],
                "cam_px": [r["camera"]["translation_mag_px"] if r["camera"]["camera_motion_status"] == "SOLVED" else None for r in frame_rows],
            }
            print(f"[phase3] {sid}: {n_f}f in {src_wall}s ({bench_by_src[sid]['throughput_fps']} fps) | gaze_unk={unc_by_src[sid]['eye_gaze_unknown_ratio']*100:.1f}% cam_unk={unc_by_src[sid]['camera_motion_unknown_ratio']*100:.1f}% events={len(src_events)}", file=sys.stderr, flush=True)
    finally:
        face_lm.close()
        hand_lm.close()
        pose_lm.close()

    # Check source integrity after analysis.
    src_integrity = {s["source_id"]: sha256_file(Path(s["path"])) == s["sha256"] for s in sources}

    # Separate condition evaluation (glasses, look-down, low-texture, hand motion).
    separate_eval = {
        "glasses_and_glare": {
            "per_source_glasses_suspected_ratio": {k: v["glasses_suspected_ratio"] for k, v in unc_by_src.items()},
            "per_source_glare_triggered_ratio": {k: v["eye_glare_triggered_ratio"] for k, v in unc_by_src.items()},
            "per_source_gaze_unknown_ratio": {k: v["eye_gaze_unknown_ratio"] for k, v in unc_by_src.items()},
            "human_accuracy_status": "NOT_ASSESSED",
        },
        "look_down_head_vs_gaze": {
            "head_look_down_events": sum(1 for e in all_events if e["event_type"] == "possible_look_down_head"),
            "eye_gaze_look_down_events": sum(1 for e in all_events if e["event_type"] == "possible_look_down_gaze"),
            "normal_blinks_excluded_from_errors": sum(1 for e in all_events if e["event_type"] == "blink_normal"),
            "pre_take_prep_events": sum(1 for e in all_events if e["event_type"] == "possible_pre_take_prep"),
            "human_accuracy_status": "NOT_ASSESSED",
        },
        "low_texture_and_camera_flow": {
            "per_source_low_texture_ratio": {k: v["background_low_texture_ratio"] for k, v in unc_by_src.items()},
            "per_source_camera_unknown_ratio": {k: v["camera_motion_unknown_ratio"] for k, v in unc_by_src.items()},
            "camera_shake_or_pan_events": sum(1 for e in all_events if e["event_type"] == "camera_shake_or_pan"),
            "human_accuracy_status": "NOT_ASSESSED",
        },
        "hand_and_body_motion": {
            "per_source_hand_detected_ratio": {k: v["hand_detected_ratio"] for k, v in perf_by_src.items()},
            "hand_gesture_events": sum(1 for e in all_events if e["event_type"] == "hand_gesture_motion"),
            "human_accuracy_status": "NOT_ASSESSED",
        },
    }

    now_utc = datetime.now(timezone.utc).isoformat()
    policy = {
        "cpu_only": True,
        "observational_only": True,
        "independent_of_speech_confirmation": True,
        "identity_recognition_performed": False,
        "eye_tracker_applied_to_edit": False,
        "camera_3d_tracker_applied_to_edit": False,
        "cuts_applied": False,
        "paid_apis_used": False,
        "gemini_used": False,
        "source_integrity_all_unchanged": all(src_integrity.values()),
    }

    performance_doc = {"schema_version": "1.0.0", "phase3_version": PHASE3_VERSION, "generated_at_utc": now_utc, "policy": policy, "by_source": perf_by_src}
    quality_doc = {"schema_version": "1.0.0", "phase3_version": PHASE3_VERSION, "generated_at_utc": now_utc, "proxy_caveat": "720x1280 8-bit proxy analysis cannot certify 4K focus, sensor clipping, or superwhite recovery.", "by_source": qual_by_src}
    uncertainty_doc = {"schema_version": "1.0.0", "phase3_version": PHASE3_VERSION, "generated_at_utc": now_utc, "by_source": unc_by_src, "separate_condition_evaluation": separate_eval}
    bench_doc = {
        "schema_version": "1.0.0",
        "phase3_version": PHASE3_VERSION,
        "generated_at_utc": now_utc,
        "host_profile": collect_host_profile(),
        "models_manifest": json.loads((root / cfg["models"]["dir"] / "MODELS_MANIFEST.json").read_text(encoding="utf-8")),
        "total_frames": total_frames,
        "total_wall_sec": round(total_wall, 4),
        "overall_fps": round(total_frames / max(1e-6, total_wall), 2),
        "peak_rss_mb": _peak_rss_mb(),
        "by_source": bench_by_src,
        "source_integrity_after_phase3": src_integrity,
    }

    # Blank human review CSV.
    csv_path = out_dir / "vision_ground_truth_review.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        cols = ["event_id", "source_id", "event_type", "start_sec", "end_sec", "start_frame", "end_frame_exclusive", "editorial_severity", "human_verdict", "human_start_ms_verified", "human_end_ms_verified", "notes"]
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for ev in all_events:
            writer.writerow({
                "event_id": ev["event_id"], "source_id": ev["source_id"], "event_type": ev["event_type"],
                "start_sec": ev["start_sec"], "end_sec": ev["end_sec"],
                "start_frame": ev["start_frame"], "end_frame_exclusive": ev["end_frame_exclusive"],
                "editorial_severity": ev["editorial_severity"],
                "human_verdict": "", "human_start_ms_verified": "", "human_end_ms_verified": "", "notes": "",
            })
    eval_doc = evaluate_vision_human_csv(csv_path)

    for fname, obj in (
        ("performance.json", performance_doc),
        ("vision_events.json", all_events),
        ("visual_quality.json", quality_doc),
        ("uncertainty.json", uncertainty_doc),
        ("vision_benchmark.json", bench_doc),
        ("vision_evaluation.json", eval_doc),
        ("overlays_index.json", overlay_records),
    ):
        (out_dir / fname).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

    from .workbench import build_vision_workbench_html
    build_vision_workbench_html(
        performance=performance_doc,
        events=all_events,
        quality=quality_doc,
        uncertainty=uncertainty_doc,
        overlays=overlay_records,
        series_by_source=series_by_src,
        out_path=out_dir / "review_vision_workbench.html",
    )

    return {
        "status": "COMPLETE",
        "total_frames": total_frames,
        "total_wall_sec": bench_doc["total_wall_sec"],
        "overall_fps": bench_doc["overall_fps"],
        "peak_rss_mb": bench_doc["peak_rss_mb"],
        "event_count": len(all_events),
        "overlay_count": len(overlay_records),
        "evaluation_status": eval_doc["status"],
    }
