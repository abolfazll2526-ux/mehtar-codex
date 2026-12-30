"""Multimodal evidence-vector fusion and editorial focal-moment extractor (v0.6.0).

Strict invariants:
- NEVER blindly averages modality scores into a single truth number.
- Each vector (audio, visual, content, continuity) reports its own confidence,
  data coverage ratio, raw observations, and limitations.
- Loudness peak alone is NEVER claimed as semantic emphasis or emotion.
- Head/hand/gaze events are strictly observational (`eye_gaze=UNKNOWN` preserved).
- All proposals have `applied=false`, `final_take_selected=None`.
"""

from __future__ import annotations

from typing import Any

from .timeline import compute_overlap_sec


def _event_overlaps_take(ev: dict[str, Any], take_span: dict[str, Any]) -> tuple[bool, str]:
    ov, status = compute_overlap_sec(ev, take_span)
    if ov is None:
        return True, status  # Preserve incomplete-span events as uncertain caveats rather than silently dropping!
    return ov > 0.0, status


def _extract_editorial_moments_for_take(
    *,
    take: dict[str, Any],
    prosody_evs: list[dict[str, Any]],
    vision_evs: list[dict[str, Any]],
    cue_evs: list[dict[str, Any]],
    word_evs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract observational candidate moments without applying cuts or asserting intent."""
    moments: list[dict[str, Any]] = []
    seq = 0
    tid = take["take_id"]
    sid = take["source_id"]

    def add_m(mtype: str, ev_id: str | None, start_sec: float | None, end_sec: float | None, obs: str, conf: float | None, note: str, extra: dict[str, Any] | None = None) -> None:
        nonlocal seq
        seq += 1
        moments.append(
            {
                "moment_id": f"{tid}_MOM_{seq:03d}",
                "source_id": sid,
                "moment_type": mtype,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "confidence": conf,
                "observation": obs,
                "semantic_emphasis_claim": False,
                "emotion_intent_claim": False,
                "applied": False,
                "evidence_ids": [ev_id] if ev_id else [],
                "note": note,
                "details": extra or {},
            }
        )

    # Sentence start / end boundary candidates.
    add_m("sentence_start_candidate", tid, take["start_sec"], min(take["end_sec"], take["start_sec"] + 0.08), "شروع عبارت گفتاری (نیازمند بررسی waveform قبل از برش)", 0.72, "Unverified ASR/VAD boundary.")
    add_m("sentence_end_candidate", tid, max(take["start_sec"], take["end_sec"] - 0.08), take["end_sec"], "پایان عبارت گفتاری", 0.72, "Unverified ASR/VAD boundary.")

    # Meaningful pauses preserved (never auto-cut!).
    for pe in prosody_evs:
        et = pe["event_type"]
        if et.startswith("pause_"):
            add_m("meaningful_pause_candidate", pe["event_id"], pe["start_sec"], pe["end_sec"], f"مکث آکوستیکی ({et})", pe["payload"].get("confidence"), "حذف خودکار مجاز نیست؛ مکث معنادار/نمایشی باید توسط انسان بررسی شود.")
        elif et == "acoustic_emphasis_peak":
            # Only flag as emphasis candidate when accompanied by >=1 lexical/word overlap OR strong non-noise attack.
            has_word = any(
                w["start_sec"] is not None and w["end_sec"] is not None
                and pe["start_sec"] is not None and pe["end_sec"] is not None
                and min(pe["end_sec"], w["end_sec"]) > max(pe["start_sec"], w["start_sec"])
                for w in word_evs
            )
            peak_note = "اوج انرژی آکوستیکی؛ تأکید معنایی یا احساس قطعی محسوب نمی‌شود (NOT_ASSESSED)."
            m_type = "speech_emphasis_candidate" if has_word else "acoustic_peak_no_word_evidence"
            add_m(m_type, pe["event_id"], pe["start_sec"], pe["end_sec"], "قلهٔ آکوستیکی (RMS+حمله/F0)", pe["payload"].get("confidence"), peak_note, {"has_overlapping_asr_word": has_word})

    # Observational vision moments (hand/head gesture, gaze unknown, shot/framing shake/blur).
    for ve in vision_evs:
        et = ve["event_type"]
        if et == "blink_normal":
            continue  # Normal blink never becomes an editorial defect/cut cue!
        if et in {"possible_look_down_head", "possible_pre_take_prep"}:
            add_m("head_or_gaze_observation", ve["event_id"], ve["start_sec"], ve["end_sec"], f"مشاهدهٔ جهت سر ({et})؛ جهت نگاه چشم جدا و UNKNOWN با عینک قرمز است.", ve["payload"].get("confidence"), "Observational only.")
        elif et in {"camera_shake_or_pan", "blur_or_defocus_drop"}:
            add_m("shot_or_framing_change_candidate", ve["event_id"], ve["start_sec"], ve["end_sec"], f"تغییر/ناپایداری نما ({et})", ve["payload"].get("confidence"), "Observational camera stability signal; no stabilize/cut applied.")
        elif et == "visual_pause_stillness":
            add_m("hand_or_head_stillness_observation", ve["event_id"], ve["start_sec"], ve["end_sec"], "مکث تصویری/سکون سوژه", ve["payload"].get("confidence"), "Observational only.")

    # Element/typography/SFX entry cue candidates from Phase 4 (always applied=false).
    for ce in cue_evs:
        add_m("element_entry_cue_candidate", ce["event_id"], ce["start_sec"], ce["end_sec"], f"کاندیدای ورود المان/تایپو/SFX ({ce['event_type']})", ce["payload"].get("confidence"), "Proposal only; applied=false. SFX peak aligned to energy peak, not file start.", ce["payload"].get("details"))

    moments.sort(key=lambda m: (m["start_sec"] if m["start_sec"] is not None else -1.0, m["moment_id"]))
    return moments


def build_multimodal_fusion_beats(
    *,
    semantic_beats: list[dict[str, Any]],
    ranked_groups: list[dict[str, Any]],
    timeline_events: list[dict[str, Any]],
    conflict_register: list[dict[str, Any]],
    vision_uncertainty_by_source: dict[str, Any],
    prosody_by_source: dict[str, Any],
    phase5_evidence_index: list[dict[str, Any]],
    phase4_plots_by_source: dict[str, str],
) -> list[dict[str, Any]]:
    """Fuse separate evidence vectors per semantic beat with explicit conflicts and zero auto-cuts."""
    group_map = {g["group_id"]: g for g in ranked_groups}
    ev_idx_by_take = {it["take_id"]: it for it in phase5_evidence_index}

    fused_beats: list[dict[str, Any]] = []
    for sbeat in semantic_beats:
        gid = sbeat["group_id"]
        grp = group_map[gid]
        takes = grp.get("ranking", [])
        beat_conflicts = [
            c for c in conflict_register
            if c.get("beat_or_group_id") == gid
            or (c.get("beat_or_group_id") is None and any(s in sbeat["source_ids"] for s in c.get("source_ids", [])))
        ]

        source_ranges: list[dict[str, Any]] = []
        text_candidates: list[dict[str, Any]] = []
        beat_vision_evs: list[dict[str, Any]] = []
        beat_prosody_evs: list[dict[str, Any]] = []
        beat_moments: list[dict[str, Any]] = []
        evidence_ids: list[str] = []
        parallel_take_candidates: list[dict[str, Any]] = []

        # Track per-modality coverage across takes in this beat.
        aud_covs, vis_covs, cont_covs = [], [], []
        aud_lims, vis_lims, cont_lims, cont_notes = set(), set(), set(), []

        for t in takes:
            tid = t["take_id"]
            sid = t["source_id"]
            evidence_ids.append(tid)
            span_rec = {
                "take_id": tid,
                "source_id": sid,
                "segment_ids": t.get("segment_ids", []),
                "start_sec": t["start_sec"],
                "end_sec": t["end_sec"],
                "start_frame": t["start_frame"],
                "end_frame_exclusive": t["end_frame_exclusive"],
                "start_pts": t.get("start_pts"),
                "end_pts": t.get("end_pts"),
                "time_base": t.get("time_base"),
                "fps_rational": t.get("fps_rational"),
            }
            source_ranges.append(span_rec)
            text_candidates.append(
                {
                    "take_id": tid,
                    "source_id": sid,
                    "take_category": t.get("take_category"),
                    "text_raw": t.get("text_raw"),
                    "text_display": t.get("text_display"),
                    "asr_mean_word_confidence": t.get("observations", {}).get("content_obs", {}).get("asr_mean_word_confidence"),
                    "disagreement_count": t.get("observations", {}).get("content_obs", {}).get("disagreement_count", 0),
                    "verification_status": "UNVERIFIED_ASR",
                }
            )

            # Gather timeline events overlapping this take (including incomplete-span caveats!).
            t_words, t_vis, t_pro, t_cues = [], [], [], []
            partial_overlap_notes = []
            for ev in timeline_events:
                if ev["source_id"] != sid:
                    continue
                ok, ov_stat = _event_overlaps_take(ev, span_rec)
                if not ok:
                    continue
                if ov_stat in {"UNKNOWN_INCOMPLETE_SPAN", "PARTIAL_TIMEBASE_FPS_DIFF"}:
                    partial_overlap_notes.append(f"{ev['event_id']}:{ov_stat}")
                mod = ev["modality"]
                if mod == "asr_word":
                    t_words.append(ev)
                elif mod == "vision":
                    t_vis.append(ev)
                elif mod in {"prosody", "prosody_control"}:
                    t_pro.append(ev)
                elif mod == "editorial_cue_proposal":
                    t_cues.append(ev)

            beat_vision_evs.extend(t_vis)
            beat_prosody_evs.extend(t_pro)
            evidence_ids.extend([e["event_id"] for e in t_vis if e["event_type"] != "blink_normal"][:20])
            evidence_ids.extend([e["event_id"] for e in t_pro][:20])

            moms = _extract_editorial_moments_for_take(
                take=t, prosody_evs=t_pro, vision_evs=t_vis, cue_evs=t_cues, word_evs=t_words
            )
            beat_moments.extend(moms)

            obs = t.get("observations", {})
            d_obs = obs.get("delivery_obs", {})
            v_obs = obs.get("visual_obs", {})
            c_obs = obs.get("content_obs", {})
            dc = t.get("data_coverage", {})
            aud_covs.append(dc.get("delivery_ratio", 0.0))
            vis_covs.append(dc.get("visual_ratio", 0.0))
            cont_covs.append(dc.get("content_ratio", 0.0))

            if d_obs.get("elevated_ambient_noise_floor"):
                aud_lims.add(f"{sid}: elevated ambient noise floor ({d_obs.get('clip_noise_floor_dbfs_p15')} dBFS)")
            if d_obs.get("f0_ceiling_500hz_hits", 0) > 0:
                aud_lims.add(f"{tid}: {d_obs['f0_ceiling_500hz_hits']} F0 frames hit 500 Hz ceiling")
            aud_lims.add("Semantic emphasis & emotion from RMS/F0 remain NOT_ASSESSED.")

            g_unk = float(v_obs.get("eye_gaze_unknown_ratio", vision_uncertainty_by_source.get(sid, {}).get("eye_gaze_unknown_ratio", 1.0)))
            if g_unk >= 0.5:
                vis_lims.add(f"{sid}: eye gaze UNKNOWN on {round(g_unk*100,1)}% frames due to red-glasses glare")
            if v_obs.get("blur_drop_events", 0) > 0:
                vis_lims.add(f"{tid}: {v_obs['blur_drop_events']} blur/defocus drop event(s)")
            if v_obs.get("camera_shake_events", 0) > 0:
                vis_lims.add(f"{tid}: {v_obs['camera_shake_events']} camera shake/pan event(s)")
            vis_lims.add("Proxy 8-bit exposure/sharpness only; 4K validation required before final grade.")

            if c_obs.get("disagreement_count", 0) > 0:
                cont_lims.add(f"{tid}: {c_obs['disagreement_count']} overlapping 3-way ASR disagreements")
            if c_obs.get("scenario_match_status") != "MATCHED_BRIEF_BEAT":
                cont_lims.add(f"{tid}: no matching full verbatim script beat (NOT_ASSESSED)")
            if partial_overlap_notes:
                cont_lims.add(f"{tid}: {len(partial_overlap_notes)} incomplete/FPS-diff event overlap caveats")

            # Add word-level real local-aligned confidence average from merged Phase 2/2.1 words!
            w_confs = [float(w["payload"]["confidence"]) for w in t_words if w["payload"].get("confidence") is not None]
            ev_ref = ev_idx_by_take.get(tid, {})
            parallel_take_candidates.append(
                {
                    "take_id": tid,
                    "source_id": sid,
                    "take_category": t.get("take_category"),
                    "phase5_verdict_uncalibrated": t.get("comparison_verdict"),
                    "phase5_score_uncalibrated": t.get("scores_uncalibrated", {}).get("composite_0_100"),
                    "merged_aligned_word_count": len(t_words),
                    "merged_mean_word_confidence": round(sum(w_confs) / len(w_confs), 4) if w_confs else None,
                    "speaker_label": "UNKNOWN",
                    "evidence_audio_rel": f"../phase5/{ev_ref['audio_rel']}" if ev_ref.get("audio_rel") else None,
                    "evidence_frame_rel": f"../phase5/{ev_ref['frame_rel']}" if ev_ref.get("frame_rel") else None,
                    "prosody_plot_rel": phase4_plots_by_source.get(sid),
                    "applied": False,
                    "is_definitive_selection": False,
                }
            )
            cont_notes.append(f"{tid} ({sid}) hands_lower_text_zone={v_obs.get('hands_lower_text_zone_overlap_ratio')}, face_lower_text_zone={v_obs.get('face_lower_text_zone_overlap_ratio')}")

        # Compute independent modality confidences (strictly separated, never blindly merged into fake accuracy!).
        mean_aud_cov = round(sum(aud_covs) / len(aud_covs), 4) if aud_covs else 0.0
        mean_vis_cov = round(sum(vis_covs) / len(vis_covs), 4) if vis_covs else 0.0
        mean_cont_cov = round(sum(cont_covs) / len(cont_covs), 4) if cont_covs else 0.0

        aud_conf = round(0.70 * mean_aud_cov * (0.85 if any("noise floor" in x for x in aud_lims) else 1.0) * (0.90 if any("500 Hz" in x for x in aud_lims) else 1.0), 3) if mean_aud_cov > 0 else None
        vis_conf = round(0.75 * mean_vis_cov * (0.88 if any("blur" in x or "shake" in x for x in vis_lims) else 1.0), 3) if mean_vis_cov > 0 else None
        total_dis = sum(tc["disagreement_count"] for tc in text_candidates)
        cont_conf = round(0.65 * mean_cont_cov * max(0.45, 1.0 - 0.05 * total_dis), 3) if mean_cont_cov > 0 else None

        has_hybrid = grp.get("hybrid_combination_proposal") is not None
        lip_sync = "UNKNOWN" if has_hybrid or len(sbeat["source_ids"]) > 1 else "NOT_ASSESSED"

        blocking_conflicts = [c for c in beat_conflicts if c.get("blocks_auto_selection")]
        review_required = bool(blocking_conflicts) or len(takes) > 1 or sbeat["semantic_classification"]["label_certainty"] != "HUMAN_VERIFIED"

        # Build concise editorial constraints anchored to real evidence & brief data.
        constraints: list[str] = [
            "applied=false — هیچ کات، حذف برداشت یا انتخاب نهایی اعمال نشده است.",
            "گفتار دقیق و اعدادی/نام‌های برند بدون تغییر معنایی حفظ شوند.",
        ]
        if sbeat.get("position_constraint") == "end_only":
            constraints.append("مطابق بریف شین، بیت «زبون خنده بچه‌ها رو بلدی» فقط در پایان قرار بگیرد.")
        if grp.get("is_complementary_unique"):
            constraints.append("بیت مکمل یکتا است؛ به‌عنوان برداشت تکراری حذف نشود.")
        if has_hybrid:
            constraints.append("پیشنهاد ترکیبی صوت/تصویر فقط با تأیید هم‌ارزی متن، زمان‌بندی، پیوستگی و لب‌خوانی (UNKNOWN) مجاز است.")
        if any(c["conflict_type"] == "CLOSE_RANKING_MARGIN" for c in beat_conflicts):
            constraints.append("اختلاف امتیاز ۱٫۸۲ مجازکنندهٔ انتخاب خودکار نیست؛ داوری انسانی الزامی است.")
        if any(c["conflict_type"] == "FOREGROUND_DARK_OBJECT_NOT_IN_PROXY_METRIC" for c in beat_conflicts):
            constraints.append("جسم تیره (لپ‌تاپ/پایه) در گوشهٔ پایین راست C1532 نیازمند بررسی قاب/تایپوگرافی است.")

        fused_beats.append(
            {
                "beat_id": sbeat["beat_id"],
                "group_id": gid,
                "is_complementary_unique": sbeat["is_complementary_unique"],
                "source_ranges": source_ranges,
                "text_candidates": text_candidates,
                "semantic_role_candidates": sbeat["semantic_classification"],
                "critical_facts_protected": sbeat["semantic_classification"]["critical_facts_protected"],
                "evidence_vectors": {
                    "audio": {
                        "confidence": aud_conf,
                        "coverage_ratio": mean_aud_cov,
                        "status": "OBSERVATIONAL_MEASURED" if mean_aud_cov > 0 else "NOT_ASSESSED",
                        "limitations": sorted(aud_lims),
                        "clip_baselines": {sid: (prosody_by_source.get(sid, {}) or {}).get("baseline") for sid in sbeat["source_ids"]},
                    },
                    "visual": {
                        "confidence": vis_conf,
                        "coverage_ratio": mean_vis_cov,
                        "status": "PROXY_8BIT_OBSERVATIONAL" if mean_vis_cov > 0 else "NOT_ASSESSED",
                        "limitations": sorted(vis_lims),
                    },
                    "content": {
                        "confidence": cont_conf,
                        "coverage_ratio": mean_cont_cov,
                        "status": "UNVERIFIED_ASR_CANDIDATE",
                        "limitations": sorted(cont_lims),
                        "scenario_alignment_status": sbeat["scenario_alignment_status"],
                    },
                    "continuity": {
                        "confidence": None,
                        "coverage_ratio": 0.0 if len(takes) > 1 else None,
                        "status": "NOT_ASSESSED_PENDING_HUMAN_REVIEW",
                        "lip_sync_feasibility": lip_sync,
                        "position_constraint": sbeat.get("position_constraint"),
                        "notes": cont_notes,
                    },
                },
                "visual_events": beat_vision_evs,
                "prosody_events": beat_prosody_evs,
                "editorial_moment_candidates": beat_moments,
                "parallel_take_candidates": parallel_take_candidates,
                "hybrid_combination_proposal": grp.get("hybrid_combination_proposal"),
                "confidence": {
                    "overall_status": "NOT_ASSESSED_SEPARATE_VECTORS_ONLY",
                    "audio": aud_conf,
                    "visual": vis_conf,
                    "content": cont_conf,
                    "continuity": None,
                    "note": "نمرات مدالیته‌ها کورکورانه ترکیب نشده‌اند؛ کالیبراسیون مصنوعی جای داوری انسانی نیست.",
                },
                "conflicts": [c["conflict_id"] for c in beat_conflicts],
                "review_required": review_required,
                "evidence_ids": sorted(set(evidence_ids)),
                "editorial_constraints": constraints,
                "applied": False,
                "final_take_selected": None,
                "speaker_label": "UNKNOWN",
            }
        )
    return fused_beats
