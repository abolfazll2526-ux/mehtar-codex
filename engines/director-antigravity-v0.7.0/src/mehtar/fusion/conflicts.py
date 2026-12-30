"""Explicit open conflict register preserving all cross-phase & cross-model disagreements."""

from __future__ import annotations

from typing import Any


def build_conflict_register(
    *,
    ranked_groups: list[dict[str, Any]],
    disagreements: list[dict[str, Any]],
    timeline_stats: dict[str, Any],
    prosody_by_source: dict[str, Any],
    vision_uncertainty_by_source: dict[str, Any],
    phase5_manual_visual_notes: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Never flatten or average disagreements; record each explicitly with review_required=True."""
    conflicts: list[dict[str, Any]] = []
    seq = 0

    def add(
        *,
        conflict_type: str,
        severity: str,
        source_ids: list[str],
        beat_or_group_id: str | None,
        summary: str,
        evidence_ids: list[str],
        blocks_auto_selection: bool,
        details: dict[str, Any] | None = None,
    ) -> None:
        nonlocal seq
        seq += 1
        conflicts.append(
            {
                "conflict_id": f"CONF_{seq:03d}",
                "conflict_type": conflict_type,
                "severity": severity,
                "source_ids": sorted(set(source_ids)),
                "beat_or_group_id": beat_or_group_id,
                "summary": summary,
                "evidence_ids": evidence_ids,
                "blocks_auto_selection": blocks_auto_selection,
                "resolution_status": "OPEN_NEEDS_HUMAN_REVIEW",
                "applied": False,
                "details": details or {},
            }
        )

    # 1. Timeline integrity / negative PTS / FPS diff caveats.
    if timeline_stats.get("negative_pts_count", 0) > 0:
        add(
            conflict_type="NEGATIVE_PTS_CAVEAT",
            severity="WARNING",
            source_ids=["ALL"],
            beat_or_group_id=None,
            summary=f"{timeline_stats['negative_pts_count']} events contain signed negative PTS (preserved, never clamped).",
            evidence_ids=[],
            blocks_auto_selection=False,
        )
    if timeline_stats.get("fps_mismatch_count", 0) > 0:
        add(
            conflict_type="FPS_MISMATCH_DETECTED",
            severity="CRITICAL",
            source_ids=["ALL"],
            beat_or_group_id=None,
            summary=f"{timeline_stats['fps_mismatch_count']} events have unexpected FPS vs source stream header.",
            evidence_ids=[],
            blocks_auto_selection=True,
        )

    # 2. Per-group conflicts (margin, fact mismatch, lexical drift, audio-vs-visual hybrid tradeoff, restarts).
    for g in ranked_groups:
        gid = g["group_id"]
        takes = g.get("ranking", [])
        if g.get("has_critical_fact_conflict"):
            add(
                conflict_type="CRITICAL_FACT_CONFLICT",
                severity="CRITICAL",
                source_ids=g.get("distinct_sources", []),
                beat_or_group_id=gid,
                summary="تضاد در عدد، قیمت یا ویژگی فنی بین متن برداشت‌ها؛ ادغام خودکار مسدود شد.",
                evidence_ids=[t["take_id"] for t in takes],
                blocks_auto_selection=True,
            )

        eligible = [t for t in takes if not t.get("critical_blocks") and not g.get("is_complementary_unique")]
        if len(eligible) >= 2:
            s0 = eligible[0]["scores_uncalibrated"]["composite_0_100"] or 0.0
            s1 = eligible[1]["scores_uncalibrated"]["composite_0_100"] or 0.0
            gap = round(s0 - s1, 2)
            if gap < 5.0:
                add(
                    conflict_type="CLOSE_RANKING_MARGIN",
                    severity="CRITICAL",
                    source_ids=[eligible[0]["source_id"], eligible[1]["source_id"]],
                    beat_or_group_id=gid,
                    summary=f"اختلاف امتیاز کالیبره‌نشده بین {eligible[0]['take_id']} و {eligible[1]['take_id']} تنها {gap} امتیاز است (< 5.0)؛ انتخاب خودکار مجاز نیست.",
                    evidence_ids=[eligible[0]["take_id"], eligible[1]["take_id"]],
                    blocks_auto_selection=True,
                    details={"score_top": s0, "score_second": s1, "gap": gap, "calibration_status": "UNCALIBRATED_INITIAL_HEURISTIC"},
                )

        # Preserve lexical drift ("برای تیمه" vs "صحنت کمه") explicitly when spotted across closing takes.
        t_texts = [(t["take_id"], t["source_id"], t.get("text_raw", "")) for t in takes]
        has_timeh = [x for x in t_texts if "تیمه" in x[2]]
        has_kameh = [x for x in t_texts if "کمه" in x[2]]
        if has_timeh and has_kameh:
            add(
                conflict_type="LEXICAL_TAKE_VARIANT",
                severity="HIGH",
                source_ids=[x[1] for x in has_timeh + has_kameh],
                beat_or_group_id=gid,
                summary="اختلاف عبارت پایان بین برداشت‌ها («برای تیمه» / «سهنه تیمه» در برابر «صحنت کمه»)؛ هم‌ارزی کامل بدون شنیدن انسانی قطعی نیست.",
                evidence_ids=[x[0] for x in has_timeh + has_kameh],
                blocks_auto_selection=True,
                details={"variant_timeh": [x[0] for x in has_timeh], "variant_kameh": [x[0] for x in has_kameh]},
            )

        # Retake repeats / word corrections / incomplete restarts kept explicitly traceable.
        restarts = [t["take_id"] for t in takes if t.get("take_category") in {"RESTART", "WORD_CORRECTION", "INCOMPLETE_TAKE"}]
        if restarts:
            add(
                conflict_type="RETAKE_OR_RESTART_PRESENT",
                severity="MEDIUM",
                source_ids=sorted({t["source_id"] for t in takes if t["take_id"] in restarts}),
                beat_or_group_id=gid,
                summary="در این گروه برداشت ناقص، شروع مجدد یا تکهٔ اصلاح واژه وجود دارد و نباید وارد تایم‌لاین اصلی شود مگر با بازبینی.",
                evidence_ids=restarts,
                blocks_auto_selection=False,
            )

        hyb = g.get("hybrid_combination_proposal")
        if hyb:
            add(
                conflict_type="AUDIO_VS_VISUAL_TRADEOFF",
                severity="HIGH",
                source_ids=[hyb["delivery_audio_source_id"], hyb["visual_picture_source_id"]],
                beat_or_group_id=gid,
                summary=f"بیان/صوت برتر در {hyb['delivery_audio_candidate_take_id']} و تصویر برتر پروکسی در {hyb['visual_picture_candidate_take_id']} است؛ پیشنهاد ترکیبی صرفاً مشروط است.",
                evidence_ids=[hyb["delivery_audio_candidate_take_id"], hyb["visual_picture_candidate_take_id"]],
                blocks_auto_selection=True,
                details=hyb,
            )
            add(
                conflict_type="LIP_SYNC_FEASIBILITY_UNKNOWN",
                severity="HIGH",
                source_ids=[hyb["delivery_audio_source_id"], hyb["visual_picture_source_id"]],
                beat_or_group_id=gid,
                summary="امکان لب‌خوانی/هم‌زمانی لب برای ترکیب صوت و تصویر دو برداشت مختلف UNKNOWN / NOT_ASSESSED است.",
                evidence_ids=[hyb["delivery_audio_candidate_take_id"], hyb["visual_picture_candidate_take_id"]],
                blocks_auto_selection=True,
            )

        # Propagate Phase 4 F0 500Hz ceiling & ambient noise per take!
        for t in takes:
            flg = (t.get("observations") or {}).get("flags", {})
            if flg.get("f0_ceiling_500hz_hits", 0) > 0:
                add(
                    conflict_type="PHASE4_F0_CEILING_500HZ",
                    severity="WARNING",
                    source_ids=[t["source_id"]],
                    beat_or_group_id=gid,
                    summary=f"{t['take_id']}: برخورد {flg['f0_ceiling_500hz_hits']} فریم F0 به سقف ۵۰۰ هرتز فاز ۴ (ممکن است قفل هارمونیک باشد؛ نباید به نیت/احساس تعبیر شود).",
                    evidence_ids=[t["take_id"]],
                    blocks_auto_selection=False,
                    details={"f0_ceiling_500hz_hits": flg["f0_ceiling_500hz_hits"]},
                )
            if flg.get("elevated_ambient_noise_floor"):
                nf = (prosody_by_source.get(t["source_id"], {}) or {}).get("baseline", {}).get("noise_floor_dbfs_p15")
                add(
                    conflict_type="PHASE4_ELEVATED_NOISE_FLOOR",
                    severity="WARNING",
                    source_ids=[t["source_id"]],
                    beat_or_group_id=gid,
                    summary=f"{t['take_id']} ({t['source_id']}): کف نویز محیطی بالاتر فاز ۴ ({nf} dBFS).",
                    evidence_ids=[t["take_id"]],
                    blocks_auto_selection=False,
                    details={"noise_floor_dbfs_p15": nf},
                )

    # 3. 3-way ASR disagreement summary per source.
    by_src_dis: dict[str, list[str]] = {}
    for d in disagreements:
        by_src_dis.setdefault(d["source_id"], []).append(d["disagreement_id"])
    for sid, d_ids in sorted(by_src_dis.items()):
        add(
            conflict_type="ASR_3WAY_DISAGREEMENT_CLUSTER",
            severity="HIGH",
            source_ids=[sid],
            beat_or_group_id=None,
            summary=f"{sid}: {len(d_ids)} اختلاف سه‌مدلهٔ ASR (Small/Medium/Large-v3) باز باقی مانده است؛ متن قطعی تلقی نشود.",
            evidence_ids=d_ids,
            blocks_auto_selection=True,
        )

    # 4. Phase 3 glasses glare / gaze unknown + proxy 8-bit clipping limit.
    for sid, unc in sorted(vision_uncertainty_by_source.items()):
        g_unk = float(unc.get("eye_gaze_unknown_ratio", 0.0))
        if g_unk >= 0.50:
            add(
                conflict_type="PHASE3_GLASSES_GLARE_GAZE_UNKNOWN",
                severity="INFO",
                source_ids=[sid],
                beat_or_group_id=None,
                summary=f"{sid}: جهت نگاه در {round(g_unk*100,1)}% فریم‌ها به‌دلیل عینک قرمز و بازتاب UNKNOWN است (هرگز به‌عنوان نگاه پایین جریمه نشده).",
                evidence_ids=[],
                blocks_auto_selection=False,
                details={"eye_gaze_unknown_ratio": g_unk},
            )
    add(
        conflict_type="PROXY_8BIT_EXPOSURE_LIMIT",
        severity="INFO",
        source_ids=sorted(vision_uncertainty_by_source.keys()),
        beat_or_group_id=None,
        summary="اندازه‌گیری هایلایت و کلیپینگ بر اساس پروکسی ۸بیت است؛ بازیافت واقعی superwhite و کنترل رنگ نیازمند فایل‌های 4K است.",
        evidence_ids=[],
        blocks_auto_selection=False,
    )

    # 5. Human-observed visual notes from Phase 5 frame inspection (kept explicitly in evidence model!).
    for note in phase5_manual_visual_notes or []:
        add(
            conflict_type=note["conflict_type"],
            severity=note.get("severity", "MEDIUM"),
            source_ids=note["source_ids"],
            beat_or_group_id=note.get("beat_or_group_id"),
            summary=note["summary"],
            evidence_ids=note.get("evidence_ids", []),
            blocks_auto_selection=bool(note.get("blocks_auto_selection", False)),
            details={"observation_origin": "PHASE5_VISUAL_FRAME_INSPECTION_DATA"},
        )

    return conflicts
