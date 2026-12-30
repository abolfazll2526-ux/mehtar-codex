"""Multi-criteria UNCALIBRATED take comparison and explainable ranking engine.

Strict invariants:
- Unassessed criteria are `None` / `NOT_ASSESSED` and EXCLUDED from denominator (NEVER scored 0).
- Weights & thresholds are explicitly labeled `UNCALIBRATED_INITIAL_HEURISTIC`.
- Mehtar creative preference: delivery > visual when lighting/framing are recoverable
  and no critical error exists.
- No definitive winner is ever claimed on unverified takes (`applied: false`,
  `is_definitive_winner: false`, `human_verified: false`).
- Zero semantic/emotion claims from F0/RMS. Speaker identity ALWAYS `UNKNOWN`.
"""

from __future__ import annotations

import statistics
from typing import Any


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _lin_score(val: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.5
    return _clamp01((val - lo) / (hi - lo))


def _weighted_mean_available(scores: dict[str, float | None], weights: dict[str, float]) -> tuple[float | None, float, list[str], list[str]]:
    """Return (weighted_score_0_100, coverage_ratio, assessed_keys, unassessed_keys)."""
    w_sum = 0.0
    acc = 0.0
    assessed: list[str] = []
    unassessed: list[str] = []
    total_w = sum(weights.values()) or 1.0
    for k, w in weights.items():
        v = scores.get(k)
        if v is None:
            unassessed.append(k)
        else:
            assessed.append(k)
            w_sum += w
            acc += w * float(v)
    if w_sum <= 0.0:
        return None, 0.0, assessed, unassessed
    return round(100.0 * (acc / w_sum), 2), round(w_sum / total_w, 4), assessed, unassessed


def compute_take_evidence_metrics(
    *,
    take: dict[str, Any],
    prosody_frames: list[dict[str, Any]] | None,
    prosody_baseline: dict[str, Any] | None,
    rhythm_events: list[dict[str, Any]] | None,
    landmark_frames: list[dict[str, Any]] | None,
    vision_events: list[dict[str, Any]] | None,
    words_in_take: list[dict[str, Any]] | None,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate exact per-take-span evidence across Phases 2.1, 3, and 4."""
    thr = cfg["scoring_uncalibrated"]["thresholds"]
    sid = take["source_id"]
    s_sec, e_sec = float(take["start_sec"]), float(take["end_sec"])
    sf, ef = int(take["start_frame"]), int(take["end_frame_exclusive"])
    dur = max(0.01, e_sec - s_sec)

    # --- Delivery / Prosody (strictly observable acoustic facts) ---
    p_rows = [r for r in (prosody_frames or []) if s_sec <= float(r["t"]) <= e_sec]
    p_events = [
        ev for ev in (rhythm_events or [])
        if ev.get("source_id") == sid and min(e_sec, float(ev["end_sec"])) > max(s_sec, float(ev["start_sec"]))
    ]
    delivery_obs: dict[str, Any] = {
        "available": bool(p_rows),
        "frames_count": len(p_rows),
        "speaker_label": "UNKNOWN",
        "semantic_emphasis_status": "NOT_ASSESSED",
        "emotion_intent_status": "NOT_ASSESSED",
    }
    if p_rows:
        rms_vals = [float(r["rms_dbfs"]) for r in p_rows]
        act_rms = [float(r["rms_dbfs"]) for r in p_rows if r.get("in_vad")]
        flat_vals = [float(r["spectral_flatness"]) for r in p_rows if r.get("in_vad")] or [float(r["spectral_flatness"]) for r in p_rows]
        f0_vals = [float(r["f0_hz"]) for r in p_rows if r.get("f0_hz") is not None]
        f0_ceil_hz = float(thr.get("f0_ceiling_warn_hz", 498.0))
        f0_ceil_hits = sum(1 for hz in f0_vals if hz >= f0_ceil_hz)
        unk_ev_count = sum(1 for ev in p_events if ev.get("category") == "unknown_quarantine")
        noise_ev_count = sum(1 for ev in p_events if ev.get("event_type") == "noise_or_high_floor_segment")
        pauses = [ev for ev in p_events if str(ev.get("event_type", "")).startswith("pause_")]
        beats_in = [ev for ev in p_events if ev.get("event_type") == "speech_beat_onset"]
        noise_p15 = float((prosody_baseline or {}).get("noise_floor_dbfs_p15", -50.0))
        voiced_med = statistics.median(act_rms) if act_rms else statistics.median(rms_vals)
        snr_est = round(voiced_med - noise_p15, 2)
        dr_vals = act_rms if len(act_rms) >= 5 else rms_vals
        dr_vals_s = sorted(dr_vals)
        p95 = dr_vals_s[min(len(dr_vals_s) - 1, int(0.95 * len(dr_vals_s)))]
        p05 = dr_vals_s[int(0.05 * len(dr_vals_s))]
        onset_rate = round(len(beats_in) / max(0.4, len(act_rms) * 0.01), 3) if act_rms else None
        base_rate = (prosody_baseline or {}).get("median_onset_rate_per_voiced_sec")

        delivery_obs.update(
            {
                "voiced_rms_median_dbfs": round(voiced_med, 2),
                "clip_noise_floor_dbfs_p15": round(noise_p15, 2),
                "snr_estimate_db": snr_est,
                "elevated_ambient_noise_floor": noise_p15 > float(thr.get("ambient_noise_floor_warn_dbfs", -38.0)),
                "dynamic_range_p95_p5_db": round(p95 - p05, 2),
                "mean_spectral_flatness": round(sum(flat_vals) / len(flat_vals), 4),
                "f0_valid_frames": len(f0_vals),
                "f0_median_hz": round(statistics.median(f0_vals), 2) if f0_vals else None,
                "f0_ceiling_500hz_hits": f0_ceil_hits,
                "unknown_quarantine_events": unk_ev_count,
                "noise_events": noise_ev_count,
                "pause_events_preserved": len(pauses),
                "speech_beat_onsets_in_take": len(beats_in),
                "local_onset_rate_proxy": onset_rate if onset_rate and onset_rate > 0 else base_rate,
                "clip_median_onset_rate_proxy": base_rate,
                "pause_policy": "MEANINGFUL_PAUSES_PRESERVED_NOT_AUTO_PENALIZED",
            }
        )

    # --- Visual / Performance (Phase 3 proxy-8bit observations) ---
    v_rows = [r for r in (landmark_frames or []) if sf <= int(r["frame_index"]) < ef]
    v_events = [
        ev for ev in (vision_events or [])
        if ev.get("source_id") == sid and min(ef, int(ev["end_frame_exclusive"])) > max(sf, int(ev["start_frame"]))
    ]
    visual_obs: dict[str, Any] = {
        "available": bool(v_rows),
        "frames_count": len(v_rows),
        "quality_basis": "PROXY_8BIT_ESTIMATE_NOT_4K_SUPERWHITE_RECOVERY",
        "blink_policy": "NORMAL_BLINK_NOT_PENALIZED",
    }
    if v_rows:
        n_v = len(v_rows)
        face_ratio = sum(1 for r in v_rows if r.get("face_detected")) / n_v
        hand_ratio = sum(1 for r in v_rows if int(r.get("hand_count", 0)) > 0) / n_v
        gaze_unk_ratio = sum(1 for r in v_rows if (r.get("gaze") or {}).get("eye_gaze_status") == "UNKNOWN") / n_v
        cam_unk_ratio = sum(1 for r in v_rows if (r.get("camera") or {}).get("camera_motion_status") == "UNKNOWN") / n_v
        sharp_face = [float(r["quality"]["sharpness_face_laplacian"]) for r in v_rows if r.get("quality", {}).get("sharpness_face_laplacian") is not None]
        sharp_full = [float(r["quality"]["sharpness_full_laplacian"]) for r in v_rows if r.get("quality", {}).get("sharpness_full_laplacian") is not None]
        luma = [float(r["quality"]["luma_mean"]) for r in v_rows if r.get("quality", {}).get("luma_mean") is not None]
        hi235 = [float(r["quality"]["highlight_ge235_ratio_proxy"]) for r in v_rows if r.get("quality", {}).get("highlight_ge235_ratio_proxy") is not None]
        hi250 = [float(r["quality"]["highlight_ge250_ratio_proxy"]) for r in v_rows if r.get("quality", {}).get("highlight_ge250_ratio_proxy") is not None]
        sh16 = [float(r["quality"]["shadow_clip_le16_ratio"]) for r in v_rows if r.get("quality", {}).get("shadow_clip_le16_ratio") is not None]
        face_tz = sum(1 for r in v_rows if r.get("quality", {}).get("face_overlaps_lower_text_zone")) / n_v
        hands_tz = sum(1 for r in v_rows if r.get("quality", {}).get("hands_or_body_overlap_lower_text_zone")) / n_v
        pitches = [float(r["head_pose"]["pitch_deg"]) for r in v_rows if (r.get("head_pose") or {}).get("pitch_deg") is not None]
        cam_shakes = [ev for ev in v_events if ev.get("event_type") == "camera_shake_or_pan"]
        blur_drops = [ev for ev in v_events if ev.get("event_type") == "blur_or_defocus_drop"]
        head_downs = [ev for ev in v_events if ev.get("event_type") == "possible_look_down_head"]
        still_pauses = [ev for ev in v_events if ev.get("event_type") == "visual_pause_stillness"]
        blinks_ignored = sum(1 for ev in v_events if ev.get("event_type") == "blink_normal")

        hi235_mean = sum(hi235) / len(hi235) if hi235 else 0.0
        hi250_mean = sum(hi250) / len(hi250) if hi250 else 0.0
        visual_obs.update(
            {
                "face_detected_ratio": round(face_ratio, 4),
                "hand_detected_ratio": round(hand_ratio, 4),
                "eye_gaze_unknown_ratio": round(gaze_unk_ratio, 4),
                "camera_motion_unknown_ratio": round(cam_unk_ratio, 4),
                "sharpness_face_median": round(statistics.median(sharp_face), 2) if sharp_face else None,
                "sharpness_full_median": round(statistics.median(sharp_full), 2) if sharp_full else None,
                "luma_mean": round(sum(luma) / len(luma), 2) if luma else None,
                "highlight_ge235_mean_ratio_proxy": round(hi235_mean, 4),
                "highlight_ge250_mean_ratio_proxy": round(hi250_mean, 4),
                "shadow_clip_le16_mean_ratio": round(sum(sh16) / len(sh16), 4) if sh16 else 0.0,
                "lighting_recoverable_proxy": hi235_mean <= float(thr.get("recoverable_highlight_ge235_max", 0.28)) and hi250_mean <= float(thr.get("severe_highlight_ge250_max", 0.18)),
                "face_lower_text_zone_overlap_ratio": round(face_tz, 4),
                "hands_lower_text_zone_overlap_ratio": round(hands_tz, 4),
                "head_pitch_min_med_max_deg": [round(min(pitches), 2), round(statistics.median(pitches), 2), round(max(pitches), 2)] if pitches else None,
                "camera_shake_events": len(cam_shakes),
                "blur_drop_events": len(blur_drops),
                "possible_look_down_head_events": len(head_downs),
                "visual_pause_stillness_events": len(still_pauses),
                "normal_blinks_ignored": blinks_ignored,
            }
        )

    # --- Content / Unverified ASR ---
    w_confs = [float(w["confidence"]) for w in (words_in_take or []) if w.get("confidence") is not None]
    mean_w_conf = round(sum(w_confs) / len(w_confs), 4) if w_confs else take.get("asr_mean_confidence")
    content_obs = {
        "duration_sec": round(dur, 3),
        "norm_token_count": take.get("norm_token_count", 0),
        "asr_mean_word_confidence": mean_w_conf,
        "disagreement_count": take.get("disagreement_count", 0),
        "overlapping_disagreements": take.get("overlapping_disagreements", []),
        "nearby_suspicious_tails": take.get("nearby_suspicious_tails", []),
        "critical_facts": take.get("critical_facts", {}),
        "scenario_match_status": take["reference_beat"]["match_status"],
        "scenario_keyword_coverage": take["reference_beat"].get("keyword_coverage"),
        "take_category": take.get("take_category"),
    }

    # --- Loud-but-unintelligible guard ---
    loud_unintelligible = False
    if delivery_obs["available"]:
        is_loud = delivery_obs["voiced_rms_median_dbfs"] >= float(thr.get("loud_unintelligible_min_rms_dbfs", -24.0))
        is_noisy_flat = delivery_obs["mean_spectral_flatness"] >= float(thr.get("loud_unintelligible_min_flatness", 0.28))
        is_low_conf = mean_w_conf is not None and mean_w_conf <= float(thr.get("loud_unintelligible_max_word_conf", 0.55))
        if is_loud and (is_noisy_flat or (is_low_conf and content_obs["disagreement_count"] >= 2)):
            loud_unintelligible = True

    return {
        "delivery_obs": delivery_obs,
        "visual_obs": visual_obs,
        "content_obs": content_obs,
        "flags": {
            "loud_but_unintelligible": loud_unintelligible,
            "elevated_ambient_noise_floor": bool(delivery_obs.get("elevated_ambient_noise_floor")),
            "f0_ceiling_500hz_hits": int(delivery_obs.get("f0_ceiling_500hz_hits", 0)),
        },
    }


def score_and_rank_group(
    *,
    group: dict[str, Any],
    metrics_by_take: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Score every take transparently with UNCALIBRATED dynamic-denominator weights."""
    sc_cfg = cfg["scoring_uncalibrated"]
    top_w = sc_cfg["top_weights"]
    sub_w = sc_cfg["sub_weights"]
    thr = sc_cfg["thresholds"]
    role = (group.get("reference_beat") or {}).get("role", "body")
    rate_range = thr.get(f"{role}_rate_target_range", thr.get("body_rate_target_range", [2.8, 5.0]))
    r_lo, r_hi = float(rate_range[0]), float(rate_range[1])

    ranked_takes: list[dict[str, Any]] = []
    for take in group["takes"]:
        tid = take["take_id"]
        m = metrics_by_take[tid]
        d_obs, v_obs, c_obs, flg = m["delivery_obs"], m["visual_obs"], m["content_obs"], m["flags"]

        strengths: list[str] = []
        flaws: list[str] = []
        uncertainties: list[str] = []
        critical_blocks: list[str] = []

        # --- Sub-scores: delivery_expression ---
        d_sub: dict[str, float | None] = {}
        if d_obs["available"]:
            d_sub["snr_cleanliness"] = _lin_score(d_obs["snr_estimate_db"], 12.0, 38.0)
            d_sub["observable_dynamic_range"] = _lin_score(d_obs["dynamic_range_p95_p5_db"], 10.0, 34.0)
            d_sub["acoustic_quarantine_low"] = _clamp01(1.0 - 0.14 * d_obs["unknown_quarantine_events"])
            rate = d_obs.get("local_onset_rate_proxy") or d_obs.get("clip_median_onset_rate_proxy")
            if rate is None:
                d_sub["rhythm_fit"] = None
            elif r_lo <= rate <= r_hi:
                d_sub["rhythm_fit"] = 0.90
            else:
                dist = min(abs(rate - r_lo), abs(rate - r_hi))
                d_sub["rhythm_fit"] = _clamp01(0.90 - 0.25 * dist)
            if flg["loud_but_unintelligible"]:
                d_sub["asr_acoustic_intelligibility"] = 0.15
                critical_blocks.append("loud_but_unintelligible")
                flaws.append("صدای بلند همراه با افت وضوح یا ناهمسانی شدید ASR")
            else:
                flat_s = _clamp01(1.0 - d_obs["mean_spectral_flatness"] / 0.45)
                d_sub["asr_acoustic_intelligibility"] = round(flat_s, 4)

            if d_obs["snr_estimate_db"] >= 28.0:
                strengths.append(f"کف نویز تمیز (SNR تخمینی {d_obs['snr_estimate_db']} dB)")
            if d_obs.get("elevated_ambient_noise_floor"):
                uncertainties.append(f"کف نویز محیطی بالاتر فاز ۴ ({d_obs['clip_noise_floor_dbfs_p15']} dBFS) — نیازمند بررسی شنیداری")
                flaws.append("نویز زمینهٔ بالاتر نسبت به سایر راش‌ها")
            if d_obs.get("f0_ceiling_500hz_hits", 0) > 0:
                uncertainties.append(f"برخورد {d_obs['f0_ceiling_500hz_hits']} فریم F0 به سقف ۵۰۰ هرتز فاز ۴ (ممکن است قفل هارمونیک باشد)")
            if d_obs.get("pause_events_preserved", 0) > 0:
                strengths.append(f"حفظ {d_obs['pause_events_preserved']} مکث آکوستیکی بدون حذف خودکار")
        else:
            d_sub = {k: None for k in sub_w["delivery_expression"]}
            uncertainties.append("دادهٔ پروسودی فاز ۴ موجود نیست (NOT_ASSESSED، نه صفر)")

        # --- Sub-scores: content_integrity ---
        c_sub: dict[str, float | None] = {}
        cat = take.get("take_category")
        if cat in {"INCOMPLETE_TAKE", "RESTART"}:
            c_sub["completeness"] = 0.20
            critical_blocks.append(f"incomplete_category:{cat}")
            flaws.append("جمله یا عبارت ناقص / شروع مجدد")
        elif cat == "WORD_CORRECTION":
            c_sub["completeness"] = 0.35
            critical_blocks.append("word_correction_fragment")
            flaws.append("تکهٔ اصلاح واژه (کامل نیست)")
        elif cat == "UNKNOWN":
            c_sub["completeness"] = None
            critical_blocks.append("unknown_equivalence_or_fact_conflict")
            uncertainties.append("هم‌ارزی یا فکت عددی/فنی نامطمئن (UNKNOWN)")
        else:
            c_sub["completeness"] = 0.92
            strengths.append("ساختار جملهٔ کامل در بررسی اولیه")

        dc = c_obs["disagreement_count"]
        c_sub["asr_3way_agreement"] = _clamp01(1.0 - 0.18 * dc)
        if dc >= int(thr.get("high_disagreement_count_warn", 2)):
            uncertainties.append(f"{dc} مورد اختلاف سه‌مدلهٔ ASR هم‌پوشان با این برداشت")
            flaws.append("اختلاف بین مدل‌های ASR روی این بازه")

        wc = c_obs.get("asr_mean_word_confidence")
        c_sub["word_confidence_proxy"] = round(float(wc), 4) if wc is not None else None
        if c_obs.get("nearby_suspicious_tails"):
            uncertainties.append(f"واژهٔ مشکوک انتهایی نزدیک برداشت: {c_obs['nearby_suspicious_tails']}")

        if c_obs["scenario_match_status"] == "MATCHED_BRIEF_BEAT" and c_obs.get("scenario_keyword_coverage") is not None:
            c_sub["scenario_beat_match"] = float(c_obs["scenario_keyword_coverage"])
            strengths.append(f"تطابق با بیت بریف ({take['reference_beat']['beat_id']}: {int(c_sub['scenario_beat_match']*100)}%)")
        else:
            c_sub["scenario_beat_match"] = None
            uncertainties.append("سناریوی کامل تأییدشده برای این بخش موجود نیست (NOT_ASSESSED، نه صفر)")

        # --- Sub-scores: visual_quality ---
        v_sub: dict[str, float | None] = {}
        if v_obs["available"]:
            if v_obs["face_detected_ratio"] < 0.70:
                critical_blocks.append(f"low_face_detection:{v_obs['face_detected_ratio']}")
                flaws.append("خروج یا نبود چهره در بخش بزرگی از برداشت")
            sf_med = v_obs.get("sharpness_face_median")
            v_sub["face_sharpness_proxy"] = _lin_score(sf_med, 900.0, 1850.0) if sf_med is not None else None
            if sf_med is not None and sf_med >= 1550:
                strengths.append(f"وضوح چهرهٔ پروکسی بالاتر ({sf_med})")
            shakes = v_obs.get("camera_shake_events", 0)
            blurs = v_obs.get("blur_drop_events", 0)
            v_sub["camera_stability"] = _clamp01(1.0 - 0.14 * shakes - 0.30 * blurs)
            if shakes == 0 and blurs == 0:
                strengths.append("دوربین باثبات بدون هشدار لرزش یا تاری در بازه")
            else:
                if shakes > 0:
                    flaws.append(f"{shakes} رویداد لرزش/حرکت دوربین در بازه")
                if blurs > 0:
                    flaws.append(f"{blurs} رویداد افت فوکوس/تاری در بازه")

            hi235 = v_obs["highlight_ge235_mean_ratio_proxy"]
            hi250 = v_obs["highlight_ge250_mean_ratio_proxy"]
            v_sub["exposure_recoverability_proxy"] = _clamp01(1.0 - 1.8 * hi235 - 1.5 * hi250)
            if v_obs["lighting_recoverable_proxy"]:
                if hi235 > 0.18:
                    uncertainties.append(f"ریسک هایلایت پروکسی ۸بیت ({round(hi235*100,1)}% >=235)؛ قضاوت نهایی با فایل 4K")
            else:
                flaws.append("هایلایت بالای آستانهٔ بازیابی پروکسی ۸بیت")

            face_ov = v_obs["face_lower_text_zone_overlap_ratio"]
            v_sub["framing_safe_zone"] = _clamp01(1.0 - 2.0 * face_ov)
            if face_ov > 0.25:
                critical_blocks.append("face_inside_lower_text_zone")
                flaws.append("هم‌پوشانی صورت با ناحیهٔ امن متن پایین کادر")
            v_sub["gesture_presence"] = _clamp01(0.45 + 0.55 * v_obs["hand_detected_ratio"])
            if v_obs["hand_detected_ratio"] >= 0.50:
                strengths.append(f"حضور فعال دست در کادر ({round(v_obs['hand_detected_ratio']*100,1)}%)")
            if v_obs["eye_gaze_unknown_ratio"] >= 0.50:
                uncertainties.append(f"جهت نگاه در {round(v_obs['eye_gaze_unknown_ratio']*100,1)}% فریم‌ها به‌دلیل بازتاب عینک قرمز UNKNOWN است (جریمه نشده)")
            if v_obs.get("possible_look_down_head_events", 0) > 0:
                flaws.append(f"{v_obs['possible_look_down_head_events']} هشدار احتمالی پایین بودن سر (نیازمند بازبینی)")
        else:
            v_sub = {k: None for k in sub_w["visual_quality"]}
            uncertainties.append("دادهٔ بینایی فاز ۳ موجود نیست (NOT_ASSESSED، نه صفر)")

        # Aggregate domain scores (dynamic denominator — never zero for unassessed!).
        d_score, d_cov, d_ass, d_un = _weighted_mean_available(d_sub, sub_w["delivery_expression"])
        c_score, c_cov, c_ass, c_un = _weighted_mean_available(c_sub, sub_w["content_integrity"])
        v_score, v_cov, v_ass, v_un = _weighted_mean_available(v_sub, sub_w["visual_quality"])

        top_scores = {"delivery_expression": d_score / 100.0 if d_score is not None else None,
                      "content_integrity": c_score / 100.0 if c_score is not None else None,
                      "visual_quality": v_score / 100.0 if v_score is not None else None}
        total_score, top_cov, top_ass, top_un = _weighted_mean_available(top_scores, top_w)
        # Combined data coverage = weighted average of sub-coverages across top weights.
        cov_total = round(
            (top_w["delivery_expression"] * d_cov + top_w["content_integrity"] * c_cov + top_w["visual_quality"] * v_cov) / sum(top_w.values()),
            4,
        )

        ranked_takes.append(
            {
                "take_id": tid,
                "source_id": take["source_id"],
                "segment_ids": take["segment_ids"],
                "take_category": take["take_category"],
                "group_equivalence_status": take["group_equivalence_status"],
                "start_sec": take["start_sec"],
                "end_sec": take["end_sec"],
                "start_frame": take["start_frame"],
                "end_frame_exclusive": take["end_frame_exclusive"],
                "start_pts": take.get("start_pts"),
                "end_pts": take.get("end_pts"),
                "fps_rational": take.get("fps_rational"),
                "time_base": take.get("time_base"),
                "text_raw": take["text_raw"],
                "text_display": take["text_display"],
                "speaker_label": "UNKNOWN",
                "calibration_status": cfg.get("calibration_status", "UNCALIBRATED_INITIAL_HEURISTIC"),
                "scores_uncalibrated": {
                    "composite_0_100": total_score,
                    "delivery_expression_0_100": d_score,
                    "content_integrity_0_100": c_score,
                    "visual_quality_0_100": v_score,
                    "sub_scores_0_1": {
                        "delivery_expression": {k: (round(v, 4) if v is not None else None) for k, v in d_sub.items()},
                        "content_integrity": {k: (round(v, 4) if v is not None else None) for k, v in c_sub.items()},
                        "visual_quality": {k: (round(v, 4) if v is not None else None) for k, v in v_sub.items()},
                    },
                },
                "data_coverage": {
                    "overall_ratio": cov_total,
                    "delivery_ratio": d_cov,
                    "content_ratio": c_cov,
                    "visual_ratio": v_cov,
                    "assessed_subcriteria": d_ass + c_ass + v_ass,
                    "unassessed_subcriteria": d_un + c_un + v_un,
                },
                "critical_blocks": critical_blocks,
                "strengths": strengths,
                "flaws": flaws,
                "uncertainties": uncertainties,
                "observations": m,
                "applied": False,
                "is_definitive_winner": False,
                "human_verified": False,
            }
        )

    # Sort eligible takes by composite score descending; critical-blocked items sink below unblocked items.
    ranked_takes.sort(
        key=lambda t: (
            1 if t["critical_blocks"] else 0,
            -(t["scores_uncalibrated"]["composite_0_100"] if t["scores_uncalibrated"]["composite_0_100"] is not None else -1.0),
        )
    )

    # Assign explicit comparison verdicts (NEVER "WINNER"!).
    eligible = [t for t in ranked_takes if not t["critical_blocks"] and t["take_category"] not in {"COMPLEMENTARY_DIALOGUE", "UNKNOWN"}]
    hybrid_proposal: dict[str, Any] | None = None

    if group["is_complementary_unique"]:
        for t in ranked_takes:
            t["comparison_verdict"] = "NEEDS_HUMAN_REVIEW" if (t["critical_blocks"] or len(t["uncertainties"]) >= 2) else "INCOMPARABLE"
            t["verdict_reason"] = "بیت دیالوگ یکتا/مکمل بدون برداشت تکراری برای مقایسه؛ حذف نشده است."
    elif group["has_critical_fact_conflict"]:
        for t in ranked_takes:
            t["comparison_verdict"] = "NEEDS_HUMAN_REVIEW"
            t["verdict_reason"] = "تضاد احتمالی در عدد/قیمت/فکت فنی؛ ادغام و انتخاب خودکار مسدود شد."
    else:
        for idx, t in enumerate(ranked_takes):
            if t["critical_blocks"]:
                t["comparison_verdict"] = "NEEDS_HUMAN_REVIEW"
                t["verdict_reason"] = f"مانع بحرانی برای انتخاب خودکار: {', '.join(t['critical_blocks'])}"
            elif idx == 0 and eligible:
                # If two unblocked takes are very close (<5 pts) or high ASR disagreement, require human review while noting leading candidate.
                gap = None
                if len(eligible) >= 2:
                    s0 = eligible[0]["scores_uncalibrated"]["composite_0_100"] or 0.0
                    s1 = eligible[1]["scores_uncalibrated"]["composite_0_100"] or 0.0
                    gap = round(s0 - s1, 2)
                if gap is not None and gap < 5.0:
                    t["comparison_verdict"] = "NEEDS_HUMAN_REVIEW"
                    t["verdict_reason"] = f"پیشتاز فعلی (UNCALIBRATED)، اما اختلاف امتیاز با گزینهٔ جایگزین ناچیز است ({gap} امتیاز)؛ نیازمند داوری انسانی."
                else:
                    t["comparison_verdict"] = "PREFERRED_CANDIDATE"
                    t["verdict_reason"] = "بالاترین امتیاز پیشنهادی (UNCALIBRATED) با اولویت بیان بر تصویر؛ تأیید انسانی لازم است."
            else:
                t["comparison_verdict"] = "ALTERNATIVE"
                t["verdict_reason"] = "برداشت جایگزین قابل مقایسه (تأییدنشده)."

        # Conditional hybrid proposal when one unblocked take leads delivery and another leads visual!
        if len(eligible) >= 2:
            best_deliv = max(eligible, key=lambda x: x["scores_uncalibrated"]["delivery_expression_0_100"] or -1.0)
            best_vis = max(eligible, key=lambda x: x["scores_uncalibrated"]["visual_quality_0_100"] or -1.0)
            if best_deliv["take_id"] != best_vis["take_id"]:
                hybrid_proposal = {
                    "proposal_type": "CONDITIONAL_HYBRID_AUDIO_VISUAL_COMBINATION",
                    "delivery_audio_candidate_take_id": best_deliv["take_id"],
                    "delivery_audio_source_id": best_deliv["source_id"],
                    "visual_picture_candidate_take_id": best_vis["take_id"],
                    "visual_picture_source_id": best_vis["source_id"],
                    "applied": False,
                    "constraints_required_before_any_edit": [
                        "content_equivalence_verified_by_human",
                        "exact_duration_and_timing_alignment",
                        "visual_and_lighting_continuity_check",
                        "lip_sync_feasibility_check",
                    ],
                    "lip_sync_feasibility_status": "NOT_ASSESSED",
                    "note": "صرفاً پیشنهاد مشروط ترکیبی است (بیان بهتر از یک برداشت و تصویر بهتر از برداشت دیگر)؛ هیچ برش یا جایگزینی انجام نشده است.",
                }

    return {
        "group_id": group["group_id"],
        "group_type": group["group_type"],
        "reference_beat": group["reference_beat"],
        "distinct_sources": group["distinct_sources"],
        "is_complementary_unique": group["is_complementary_unique"],
        "has_critical_fact_conflict": group["has_critical_fact_conflict"],
        "calibration_status": cfg.get("calibration_status", "UNCALIBRATED_INITIAL_HEURISTIC"),
        "weights_used_uncalibrated": sc_cfg["top_weights"],
        "ranking": ranked_takes,
        "hybrid_combination_proposal": hybrid_proposal,
        "applied": False,
        "definitive_winner": None,
        "human_verified": False,
    }
