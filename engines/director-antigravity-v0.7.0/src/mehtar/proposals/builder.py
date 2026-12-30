"""Natural sub-beat edit proposal and dual-concept technique map builder (v0.7.0).

Splits Phase 6 semantic beats strictly along REAL Phase 2.1 hardened segment / pause boundaries
(NO artificial fixed count), honors Shin ordering ('زبون خنده بچه‌ها رو بلدی' strictly at end),
produces Path A (C1532) and Path B (C1534) independent closing proposals (plus C1532_07 ref),
and cites REAL MHT-xx-yy rule IDs from MEHTAR-Standard-Rules-v1.0.json.
"""

from __future__ import annotations

from typing import Any

from .standards import resolve_rule_ids

# Real creative designs mapped cleanly by beat role (Concept A: Mehtar familiar | Concept B: fresh idea).
# ZERO Eye Tracker, ZERO 3D Camera Tracker, ZERO arrows on Shin!
_BEAT_CREATIVE_SPECS: dict[str, dict[str, Any]] = {
    "C1517_SEG001": {
        "role": "HOOK",
        "communication_goal": "جلب توجه فوری مربی‌های کاربلد زنجان و ایجاد هم‌ذات‌پنداری با انگیزه و شوق درونی آن‌ها.",
        "primary_concept": "آشنای مهتر: پالت پاستیلی شین (#F8C8DC/#BFE9FF/#D9C7FA/#FFF8ED)؛ تایپو «خیلی از» ریز مانلی، «مربی‌های» و «کاربلد زنجان» دو بخش جدا با split و blur کنترل‌شده، و مربع پاستیلی اختصاصی برای «دلشون پر از ایده و شوقه» به‌همراه قلب قطره‌ای واقعی‌نما (طبق بریف شین و MHT-12-03).",
        "alternate_concept": "ایدهٔ تازه: قاب‌بندی کلاژ کاغذی/لایهٔ ماتِ نرم (Frosted Paper-Layer)؛ ورود آرام واژه‌ها از لبهٔ یک برگهٔ یادداشت شیشه‌ای که روی سینه معلق می‌شود بدون قطره، همراه سایهٔ تماس لطیف و تغییر نور ظریف.",
        "technique": "kinetic_word_by_word_chest_rtl + split_blur + square_pastel_highlight_brief_only",
        "material": "Pastel Glass (#FFB3D9/#99E6FF/#D9B3FF/#FFE6CC) + Liquid Water subtle refraction",
        "typography": "RTL کلمه‌به‌کلمه | Meem Black تیتر + Manli تضاد ظریف؛ پایین کادر روی سینه بدون پوشاندن صورت/چشم؛ مربع فقط برای «دلشون پر از ایده و شوقه»؛ بدون پیکان.",
        "animation_curve": "Bezier غیرخطی با ease-out نرم، stagger ۳–۵ فریم و overshoot کنترل‌شده (MHT-06-01/02).",
        "framing_proposal": "تثبیت نرم با crop محافظه‌کارانه؛ حداکثر زوم انگیزه‌دار پیشنهادی ۱۰۰→۱۰۶٪ روی تأکید شوق؛ بدون Eye Tracker و بدون 3D Camera Tracker.",
        "transition_type": "tight_dialogue_open",
        "audio_cue": "narration_first + soft whoosh (peak-synced به اوج انرژی)؛ موسیقی مجاز نیمهٔ دوم فقط در صورت ارائهٔ فایل کاربر (MHT-10-05: CONDITIONAL/NOT_ASSESSED).",
        "rule_ids": ["MHT-01-01", "MHT-02-05", "MHT-03-06", "MHT-04-04", "MHT-05-01", "MHT-05-07", "MHT-06-01", "MHT-09-01", "MHT-10-01", "MHT-12-01", "MHT-12-02", "MHT-12-03"],
        "pace_zone": "hook",
        "special_square_allowed": True,
    },
    "C1517_SEG002": {
        "role": "PROBLEM_STATEMENT",
        "communication_goal": "تجسم استعارهٔ «چراغ پشت در بسته» برای بیان هدر رفتن استعداد مربیان.",
        "primary_concept": "آشنای مهتر: جدایش «اما هنر» راست و «علمشون» چپ با فونت میم، کشش ظریف لام «علمشون» و ورود «مثل چراغیه» مانلی به‌همراه المان واقعی‌نمای لامپ روشن‌شونده و سطر زیر «که پشت درهای بسته مونده» با گلس نیمه‌شفاف.",
        "alternate_concept": "ایدهٔ تازه: کنتراست نوری ملایم و افکت سایهٔ چارچوب درِ واقعی (Gobo Light Window) روی فضای پس‌زمینهٔ محوشده؛ با باز شدن تدریجی یک شکاف نور گرم همراه گفتار.",
        "technique": "rtl_split_reveal + controlled_kashida_stretch + realistic_lamp_element_overlay",
        "material": "Champagne Frosted Glass + soft rim highlight (no neon)",
        "typography": "RTL | Meem Regular/Black + Manli | حفظ اتصال حروف در کشش لام؛ بدون پیکان.",
        "animation_curve": "Anticipation کوتاه → Slow In/Out نرم؛ Follow Through روی نور لامپ.",
        "framing_proposal": "ثبت قاب پیوسته یا Push-in خیلی آرام ۱۰۰→۱۰۴٪؛ بدون Eye/3D Tracker.",
        "transition_type": "soft_match_continuation",
        "audio_cue": "ambient light click/material foley ظریف (peak-synced به لحظهٔ روشن‌شدن المان لامپ) زیر دیالوگ.",
        "rule_ids": ["MHT-01-01", "MHT-03-06", "MHT-04-04", "MHT-05-02", "MHT-06-02", "MHT-06-06", "MHT-09-01", "MHT-10-01", "MHT-11-03", "MHT-12-03"],
        "pace_zone": "hook",
        "special_square_allowed": False,
    },
    "C1517_SEG003": {
        "role": "PROBLEM_STATEMENT",
        "communication_goal": "جمع‌بندی پیامد مسئله: «نه دیده می‌شه و نه به بچه‌ها می‌رسه».",
        "primary_concept": "آشنای مهتر: جمع‌شدن استعاره به قطره و باز شدن تایپوی درشت مانلی طلایی/شامپاینی «نه دیده می‌شه و نه به بچه‌ها می‌رسه» روی سینه، با مکث تنفسی کوتاه پیش از ورود بخش معرفی.",
        "alternate_concept": "ایدهٔ تازه: محوشدن آرام تایپوهای قبلی به عمق میدان و برجسته‌شدن فقط واژه‌های کلیدی روی بک‌دراپ شفاف باریک با خط راهنمای افقی بسیار ظریف (بدون پیکان).",
        "technique": "drop_condense_to_kinetic_line + controlled_exit_suction",
        "material": "Champagne Glass Gold accent + subtle Fresnel edge",
        "typography": "Manli درشت طلایی ملایم؛ بررسی شنیداری متن «و نه به بچه‌ها می‌رسه» به‌علت نقص ASR.",
        "animation_curve": "Ease-in نرم → قفل کوتاه برای خوانایی موبایل → exit پیوسته.",
        "framing_proposal": "نگهداشت قاب پایدار؛ آماده برای J-Cut/L-Cut کوتاه به C1531.",
        "transition_type": "l_cut_candidate_to_next_source",
        "audio_cue": "soft low breath/room-tone bridge؛ بدون افت صدای ناگهانی.",
        "rule_ids": ["MHT-01-01", "MHT-03-06", "MHT-04-04", "MHT-05-01", "MHT-06-01", "MHT-09-01", "MHT-10-01", "MHT-12-03"],
        "pace_zone": "hook",
        "special_square_allowed": False,
    },
    "C1531_SEG001": {
        "role": "FOUNDER_INTRO_BRIDGE",
        "communication_goal": "اعتمادسازی با معرفی پریا محمدی و جایگاه خانه بازی شین.",
        "primary_concept": "آشنای مهتر: معرفی تمیز lower-chest glass badge (نام + «مؤسس خانه بازی شین») با پالت آبی/صورتی پاستیلی بدون پوشاندن حرکت دست‌های فعال (100% hand presence در C1531).",
        "alternate_concept": "ایدهٔ تازه: تایپوگرافی مینیمال دوخطی با پس‌زمینهٔ محو محلی فقط در حاشیهٔ پایینی، همراه ورود خط برش عمودی پاستیلی کوتاه در سمت راست (RTL).",
        "technique": "clean_lower_third_glass_card + minimal_identity_lockup",
        "material": "Milky Pastel Glass (#BFE9FF tint, soft alpha)",
        "typography": "Meem Black نام + Meem Regular عنوان؛ حفظ دقیق اسم «پریا محمدی» و برند «شین» پس از تأیید انسانی.",
        "animation_curve": "ورود Arc ملایم از راست به چپ + Slow Out نرم؛ حفظ خوانایی کامل.",
        "framing_proposal": "قاب طبیعی بدون زوم تهاجمی (حفظ حرکت دست‌ها و فضای سینه).",
        "transition_type": "j_cut_candidate_or_straight_cut",
        "audio_cue": "narration_first + subtle UI pop در لحظهٔ قفل کارت نام.",
        "rule_ids": ["MHT-01-01", "MHT-04-04", "MHT-05-01", "MHT-05-02", "MHT-06-01", "MHT-06-06", "MHT-09-01", "MHT-10-01", "MHT-12-01"],
        "pace_zone": "body",
        "special_square_allowed": False,
    },
    "C1531_SEG002": {
        "role": "EXAMPLE",
        "communication_goal": "ارائهٔ شاهد اجتماعی از استقبال خانواده‌ها در کمپ تابستونه.",
        "primary_concept": "آشنای مهتر: پیشنهاد جایگاه کارت‌های موزاییکی/شیشه مات (مشروط به دریافت رسانهٔ واقعی کمپ تابستونه از کارفرما؛ فعلاً placeholder بدون جعل تصویر!) همراه stagger ۳–۶ فریم.",
        "alternate_concept": "ایدهٔ تازه: نمایش یک نوار خط‌زمان تصویری ساده روی پایین کادر با تاکید فقط روی «کمپ تابستونه» و «استقبال عالی خانواده‌ها» در فضای منفی سمت راست/پایین.",
        "technique": "conditional_mosaic_cards_placeholder + kinetic_phrase_pair",
        "material": "Frosted Card Glass + subtle depth shadow (no neon, no mosaic over face)",
        "typography": "Meem Black + Regular | بدون جعل آمار تعداد شرکت‌کننده یا ادعای اضافی.",
        "animation_curve": "Stagger 4 فریم، overshoot ملایم (0→108→98→100 فقط شروع پیشنهادی).",
        "framing_proposal": "تثبیت نرم روی بخش‌های با هشدار لرزش کوتاه فاز ۳ (5.00s و 5.16s).",
        "transition_type": "soft_cut_on_speech_pause",
        "audio_cue": "narration_first؛ بدون SFX اضافی روی ادعای کلیدی.",
        "rule_ids": ["MHT-01-05", "MHT-02-02", "MHT-04-01", "MHT-04-04", "MHT-06-02", "MHT-06-06", "MHT-09-01", "MHT-10-01", "MHT-12-02"],
        "pace_zone": "body",
        "special_square_allowed": False,
    },
    "C1531_SEG003": {
        "role": "EXPLANATION",
        "communication_goal": "ایجاد پل احساسی و دعوت به مشارکت: «حالا می‌خوایم این سفره شادی رو با تو پهنش کنیم».",
        "primary_concept": "آشنای مهتر: تایپوی پاستیلی نرم «سفرهٔ شادی» با تاکید رنگی یاسی/صورتی و حرکت هم‌جهت با اشارهٔ دست؛ بررسی فریم‌های دارای blur/shake در حوالی 8.04–8.32s.",
        "alternate_concept": "ایدهٔ تازه: بازشدن آرام عرض متن از مرکز (Center-Expand Reveal) هم‌زمان با گشوده‌شدن عبارت «پهنش کنیم» با حرکت بسیار لطیف بدون ازدحام.",
        "technique": "gesture_synced_phrase_reveal + gentle_focus_recovery_check",
        "material": "Lilac/Ivory Satin Glass (#D9C7FA/#FFF8ED)",
        "typography": "Meem + Manli | اصلاح احتمالی «می سفره» ← «این سفره» فقط پس از شنیدن واقعی (تست رگرسیون «می‌سفره» فعال!).",
        "animation_curve": "Ease-in-out نرم هم‌ریتم با جمله.",
        "framing_proposal": "بررسی برش دقیق پیش/پس از افت فوکوس `C1531_V_BLUR_011` (`8.04–8.20s`).",
        "transition_type": "l_cut_candidate_to_cta",
        "audio_cue": "soft whoosh بسیار آرام روی پل به CTA.",
        "rule_ids": ["MHT-01-01", "MHT-02-02", "MHT-03-06", "MHT-04-01", "MHT-04-04", "MHT-05-02", "MHT-06-01", "MHT-10-01", "MHT-12-01"],
        "pace_zone": "body",
        "special_square_allowed": False,
    },
    "C1532_SEG001": {
        "role": "CTA",
        "communication_goal": "دعوت مستقیم به اقدام (ارسال رزومه در دایرکت شین برای فعالان حوزه کودک زنجان).",
        "primary_concept": "آشنای مهتر: کارت گلس دایرکت شین (بدون پیکان!) با تأکید دوکلمه‌ای «همین الان» و «دایرکت شین» به رنگ آبی پاستیلی/صورتی و بررسی پوشاندن جسم تیرهٔ پایین راست C1532.",
        "alternate_concept": "ایدهٔ تازه: قاب سادهٔ تمیز با دو گام کوتاه شماره‌گذاری‌شده («۱. فعال کودک زنجان» ← «۲. ارسال رزومه در دایرکت») با چیدمان راست‌به‌چپ خوانا در موبایل و بدون المان اضافه.",
        "technique": "direct_cta_glass_pill + clean_step_hierarchy_no_arrows",
        "material": "Clear Pastel Glass + crisp subtle border (zero arrows)",
        "typography": "Meem Black تیتر CTA + Meem Regular جزئیات؛ حفظ دقیق نام شهر «زنجان» و «دایرکت شین»؛ بدون پیکان (MHT-05-07).",
        "animation_curve": "ورود قاطع و سریع روی «همین الان»، hold خوانای طولانی برای CTA.",
        "framing_proposal": "قاب باثبات (۰ لرزش، ۰ تاری)؛ بررسی crop بسیار محدود برای کاهش دیده‌شدن جسم تیرهٔ پایین راست در C1532.",
        "transition_type": "clean_cut_to_closing_path",
        "audio_cue": "UI pop ملایم peak-synced به عبارت «دایرکت شین».",
        "rule_ids": ["MHT-01-01", "MHT-03-06", "MHT-04-04", "MHT-05-01", "MHT-05-07", "MHT-06-01", "MHT-06-06", "MHT-09-01", "MHT-10-01", "MHT-12-01"],
        "pace_zone": "body",
        "special_square_allowed": False,
    },
    "C1532_CLOSING_A": {
        "role": "CLOSING_PAYOFF",
        "communication_goal": "بیت پایانی الهام‌بخش (الزام بریف شین MHT-12-02: قرار گرفتن «زبون خنده بچه‌ها رو بلدی» در پایان).",
        "primary_concept": "آشنای مهتر (مسیر A — C1532): پایان ساده و پرقدرت روی چهرهٔ مجری، تایپوی درشت مانلی/میم «زبون خنده بچه‌ها رو بلدی» روی سینه با گلس شامپاینی لطیف و خروج نرم به فریم آرام پایان.",
        "alternate_concept": "ایدهٔ تازه (مسیر A): کاهش جزئی عناصر گرافیکی (intentional stillness) و تمرکز فقط بر کلمهٔ پایانی + صدای شفاف مجری و مکث طبیعی، بدون هرگونه جلوهٔ اضافه.",
        "technique": "closing_payoff_kinetic_minimal + intentional_breathing_hold",
        "material": "Ivory/Champagne Frosted Glass (#FFF8ED)",
        "typography": "Manli + Meem Black | بررسی شنیداری قطعی بین «برای تیمه» در C1532_04 و «صحنت کمه» در C1532_07 پیش از قفل متن!",
        "animation_curve": "ورود نرم + Hold آرام برای اثرگذاری عاطفی.",
        "framing_proposal": "قاب پایدار C1532؛ بررسی جسم تیرهٔ پایین راست (CONF_019) و مقایسه با لبخند گرم‌تر TAKE_C1532_07 (f0658, CONF_020).",
        "transition_type": "soft_resolve_out",
        "audio_cue": "narration_first + فروکش نرم موسیقی مجاز (در صورت دسترسی) و room tone طبیعی.",
        "rule_ids": ["MHT-01-01", "MHT-03-06", "MHT-04-04", "MHT-05-01", "MHT-05-07", "MHT-06-01", "MHT-09-01", "MHT-10-01", "MHT-10-06", "MHT-12-01", "MHT-12-02"],
        "pace_zone": "closing",
        "special_square_allowed": False,
    },
    "C1534_CLOSING_B": {
        "role": "CLOSING_PAYOFF",
        "communication_goal": "بیت پایانی الهام‌بخش — مسیر موازی B روی راش C1534 (بدون جسم تیره در پایین راست).",
        "primary_concept": "آشنای مهتر (مسیر B — C1534): تایپوی پاستیلی «این دعوت دقیقاً برای توهه» + «زبون خنده بچه‌ها رو بلدی» + «فقط صحنت کمه» در فضای آزاد سینه (بدون لپ‌تاپ مزاحم)؛ بدون ترک چشم و 3D Camera Tracker.",
        "alternate_concept": "ایدهٔ تازه (مسیر B): کادر بسیار تمیز با تکیه بر وضوح بالاتر چهره در پروکسی (1676.93) و دست‌های فعال، فقط یک خط زیرنویس تایپوگرافیک خوش‌ریتم بدون کارت.",
        "technique": "clean_chest_payoff_kinetic + intentional_negative_space",
        "material": "Clear Pastel Glass (#F8C8DC/#FFF8ED)",
        "typography": "Manli + Meem Black | بررسی شنیداری واژه‌های «ولدی»/«دوت» در ASR و برش پیش از دنبالهٔ مشکوک «شاید» (C1534_SEG003).",
        "animation_curve": "Ease-out تمیز، stagger کوتاه و hold نهایی.",
        "framing_proposal": "بدون جسم تیره در پیش‌زمینه؛ کنترل هایلایت پروکسی 8-bit (`19.9% >= 235`) با فایل 4K الزامی است.",
        "transition_type": "soft_resolve_out",
        "audio_cue": "بررسی دقیق ۱۴ برخورد سقف F0=500Hz فاز ۴ قبل از تأیید صدا؛ قضاوت شنیداری انسانی الزامی است (MHT-10-06).",
        "rule_ids": ["MHT-01-01", "MHT-03-06", "MHT-04-04", "MHT-05-01", "MHT-05-07", "MHT-06-01", "MHT-09-01", "MHT-10-01", "MHT-10-06", "MHT-12-01", "MHT-12-02"],
        "pace_zone": "closing",
        "special_square_allowed": False,
    },
}


def _build_single_beat(
    *,
    beat_id: str,
    spec_key: str,
    seg_records: list[dict[str, Any]],
    source_meta: dict[str, dict[str, Any]],
    fusion_beat: dict[str, Any],
    p5_take: dict[str, Any] | None,
    standard: dict[str, Any],
    cfg: dict[str, Any],
    timeline_cursor_f: int,
    parent_semantic_beat_id: str,
    path_tag: str,
    extra_evidence_ids: list[str] | None = None,
    extra_conflicts: list[str] | None = None,
    extra_notes: list[str] | None = None,
) -> tuple[dict[str, Any], int]:
    first, last = seg_records[0], seg_records[-1]
    sid = first["source_id"]
    sf = int(first["start_frame"])
    ef = int(last["end_frame_exclusive"])
    dur_f = ef - sf
    meta = source_meta[sid]
    avail_f = int(meta["frame_count"])
    head_handle = sf
    tail_handle = avail_f - ef

    spec = _BEAT_CREATIVE_SPECS[spec_key]
    ed_cfg = cfg["editing"]
    # Keep transitions strictly <= available handle frames!
    req_head = min(head_handle, int(ed_cfg.get("default_j_cut_proposal_frames", 4))) if beat_id != "BP_01" else 0
    req_tail = min(tail_handle, int(ed_cfg.get("default_l_cut_proposal_frames", 4)))

    spoken_raw = " ".join((s.get("text_raw") or "").strip() for s in seg_records)
    disp_sug = " ".join((s.get("text_display_suggested") or s.get("text_display") or s.get("text_raw") or "").strip() for s in seg_records)
    confs = [float(s["confidence"]) for s in seg_records if s.get("confidence") is not None]
    tr_conf = round(sum(confs) / len(confs), 4) if confs else None

    # Link only events overlapping this exact sub-beat frame window.
    vis_ov = [
        ev["event_id"] for ev in fusion_beat.get("visual_events", [])
        if ev["source_id"] == sid and ev.get("event_type") != "blink_normal"
        and ev["start_frame"] is not None and ev["end_frame_exclusive"] is not None
        and min(ef, int(ev["end_frame_exclusive"])) > max(sf, int(ev["start_frame"]))
    ]
    pro_ov = [
        ev["event_id"] for ev in fusion_beat.get("prosody_events", [])
        if ev["source_id"] == sid and ev["start_frame"] is not None and ev["end_frame_exclusive"] is not None
        and min(ef, int(ev["end_frame_exclusive"])) > max(sf, int(ev["start_frame"]))
    ]
    pauses_ov = [
        ev for ev in fusion_beat.get("prosody_events", [])
        if ev["source_id"] == sid and str(ev.get("event_type", "")).startswith("pause_")
        and ev["start_frame"] is not None and ev["end_frame_exclusive"] is not None
        and min(ef, int(ev["end_frame_exclusive"])) > max(sf, int(ev["start_frame"]))
    ]

    ev_ids = sorted(set([s["segment_id"] for s in seg_records] + vis_ov[:10] + pro_ov[:10] + (extra_evidence_ids or [])))
    conflict_ids = sorted(set(fusion_beat.get("conflicts", []) + (extra_conflicts or [])))
    rules_resolved = resolve_rule_ids(standard, spec["rule_ids"])

    ev_vec = fusion_beat.get("evidence_vectors", {})
    p5_v_obs = ((p5_take or {}).get("observations") or {}).get("visual_obs", {})
    p5_d_obs = ((p5_take or {}).get("observations") or {}).get("delivery_obs", {})

    beat = {
        "beat_id": beat_id,
        "path": path_tag,
        "parent_semantic_beat_id": parent_semantic_beat_id,
        "role": spec["role"],
        "source_id": sid,
        "segment_ids": [s["segment_id"] for s in seg_records],
        "start_pts": int(first["start_pts"]),
        "end_pts": int(last["end_pts"]),
        "time_base": first["time_base"],
        "fps_rational": first["fps_rational"],
        "start_sec": float(first["start_sec"]),
        "end_sec": float(last["end_sec"]),
        "start_frame": sf,
        "end_frame_exclusive": ef,
        "duration_frames": dur_f,
        "timeline_in_frame": timeline_cursor_f,
        "timeline_out_frame_exclusive": timeline_cursor_f + dur_f,
        "available_head_handle_frames": head_handle,
        "available_tail_handle_frames": tail_handle,
        "spoken_text": spoken_raw,
        "spoken_text_display_suggested": disp_sug,
        "transcript_confidence": tr_conf,
        "asr_verification_status": "UNVERIFIED_ASR",
        "communication_goal": spec["communication_goal"],
        "brand_context": cfg["brand"]["brand_name"],
        "delivery_quality": {
            "source_audio_confidence": ev_vec.get("audio", {}).get("confidence"),
            "voiced_rms_median_dbfs": p5_d_obs.get("voiced_rms_median_dbfs"),
            "snr_estimate_db": p5_d_obs.get("snr_estimate_db"),
            "elevated_ambient_noise_floor": p5_d_obs.get("elevated_ambient_noise_floor"),
            "f0_ceiling_500hz_hits": p5_d_obs.get("f0_ceiling_500hz_hits"),
            "semantic_emphasis_status": "NOT_ASSESSED",
            "emotion_intent_status": "NOT_ASSESSED",
            "meaningful_pauses_preserved": len(pauses_ov),
        },
        "visual_evidence": {
            "source_visual_confidence": ev_vec.get("visual", {}).get("confidence"),
            "quality_basis": "PROXY_8BIT_ESTIMATE_NOT_4K_SUPERWHITE_RECOVERY",
            "sharpness_face_median": p5_v_obs.get("sharpness_face_median"),
            "highlight_ge235_mean_ratio_proxy": p5_v_obs.get("highlight_ge235_mean_ratio_proxy"),
            "eye_gaze_unknown_ratio": p5_v_obs.get("eye_gaze_unknown_ratio"),
            "overlapping_vision_events": vis_ov,
        },
        "presenter_motion": {
            "hand_detected_ratio": p5_v_obs.get("hand_detected_ratio"),
            "head_pitch_min_med_max_deg": p5_v_obs.get("head_pitch_min_med_max_deg"),
            "camera_shake_events_in_take": p5_v_obs.get("camera_shake_events"),
            "observational_only": True,
        },
        "in_out_candidates": {
            "proposed_in_frame": sf,
            "proposed_out_frame_exclusive": ef,
            "status": "CANDIDATE_ONLY_CHECK_WAVEFORM_BEFORE_CUT",
            "dead_air_trim_policy": f"Shorten only purposeless dead air >= {ed_cfg['min_shortenable_dead_air_ms']}ms after listening; preserve meaningful pauses >= {ed_cfg['preserve_meaningful_pause_ms']}ms.",
            "pace_zone": spec["pace_zone"],
            "applied": False,
        },
        "framing_proposal": spec["framing_proposal"],
        "camera": spec["framing_proposal"],
        "transition_proposal": {
            "type": spec["transition_type"],
            "required_head_handle_frames": req_head,
            "required_tail_handle_frames": req_tail,
            "within_available_handles": req_head <= head_handle and req_tail <= tail_handle,
            "applied": False,
        },
        "transition": spec["transition_type"],
        "primary_concept": spec["primary_concept"],
        "alternate_concept": spec["alternate_concept"],
        "technique": spec["technique"],
        "material": spec["material"],
        "typography": spec["typography"],
        "animation_curve": spec["animation_curve"],
        "color_protection": "حفظ کامل پوست، صورت، رنگ محیط و هویت واقعی؛ پالت پاستیلی صرفاً روی گرافیک/تایپو؛ soft-knee superwhite با فایل 4K تأیید شود (MHT-09-01/MHT-12-01).",
        "compositing": "لایهٔ متن پایین سینه بدون پوشاندن چشم/دهان/دست؛ روتو پشت بدن فقط با ماسک دقیق؛ در C1532 توجه به جسم تیرهٔ پایین راست (CONF_019).",
        "audio_cue": spec["audio_cue"],
        "risk": f"تعارض‌های باز متصل ({len(conflict_ids)} مورد) و تأییدنشده بودن متن ASR و صدای نهایی (MHT-10-06).",
        "conflicts": conflict_ids,
        "evidence": ev_ids,
        "evidence_ids": ev_ids,
        "applicable_rule_ids": rules_resolved,
        "shin_constraint_flags": {
            "eye_tracker_enabled": False,
            "camera_tracker_3d_enabled": False,
            "arrows_used": False,
            "square_used_only_if_brief_phrase": spec["special_square_allowed"],
        },
        "audio_source_id": sid,
        "video_source_id": sid,
        "lip_sync_feasibility": "NOT_ASSESSED",
        "notes": extra_notes or [],
        "review_status": "PENDING_HUMAN_REVIEW",
        "applied": False,
        "final_selected": False,
    }
    return beat, timeline_cursor_f + dur_f


def build_dual_path_proposals(
    *,
    segments_hardened: list[dict[str, Any]],
    fusion_doc: dict[str, Any],
    rankings_doc: dict[str, Any],
    conflicts: list[dict[str, Any]],
    source_meta: dict[str, dict[str, Any]],
    standard: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (common_body_beats, path_a_beats, path_b_beats, decision_register)."""
    seg_by_id = {s["segment_id"]: s for s in segments_hardened}
    fb_by_id = {b["beat_id"]: b for b in fusion_doc["beats"]}
    take_by_id: dict[str, dict[str, Any]] = {}
    for g in rankings_doc.get("groups", []):
        for t in g.get("ranking", []):
            take_by_id[t["take_id"]] = t

    # Natural sub-beat decomposition driven strictly by real hardened segments (NO fake fixed count):
    # 3 (C1517) + 3 (C1531) + 1 (C1532_SEG001) = 7 shared body beats + 1 independent closing beat per A/B path!
    common_plan = [
        ("BP_01", "C1517_SEG001", ["C1517_SEG001"], "SEM_GRP_BEAT_HOOK_01_01", "TAKE_C1517_01"),
        ("BP_02", "C1517_SEG002", ["C1517_SEG002"], "SEM_GRP_BEAT_HOOK_01_01", "TAKE_C1517_01"),
        ("BP_03", "C1517_SEG003", ["C1517_SEG003"], "SEM_GRP_BEAT_HOOK_01_01", "TAKE_C1517_01"),
        ("BP_04", "C1531_SEG001", ["C1531_SEG001"], "SEM_GRP_BEAT_02", "TAKE_C1531_02"),
        ("BP_05", "C1531_SEG002", ["C1531_SEG002"], "SEM_GRP_BEAT_02", "TAKE_C1531_02"),
        ("BP_06", "C1531_SEG003", ["C1531_SEG003"], "SEM_GRP_BEAT_02", "TAKE_C1531_02"),
        ("BP_07", "C1532_SEG001", ["C1532_SEG001"], "SEM_GRP_BEAT_03", "TAKE_C1532_03"),
    ]

    common_beats: list[dict[str, Any]] = []
    cursor = 0
    for bid, skey, sids, fbid, tid in common_plan:
        b, cursor = _build_single_beat(
            beat_id=bid, spec_key=skey,
            seg_records=[seg_by_id[x] for x in sids],
            source_meta=source_meta,
            fusion_beat=fb_by_id[fbid],
            p5_take=take_by_id.get(tid),
            standard=standard,
            cfg=cfg,
            timeline_cursor_f=cursor,
            parent_semantic_beat_id=fbid,
            path_tag="SHARED_COMMON",
            extra_evidence_ids=[tid],
        )
        common_beats.append(b)

    closing_fb = fb_by_id["SEM_GRP_BEAT_CLOSING_01_04"]
    closing_conflicts = [c["conflict_id"] for c in conflicts if c.get("beat_or_group_id") == "GRP_BEAT_CLOSING_01_04"]

    # Path A: C1532 closing take (TAKE_C1532_04, explicitly noting TAKE_C1532_07 alternative & 1.82 margin!).
    beat_8a, _ = _build_single_beat(
        beat_id="BP_08A", spec_key="C1532_CLOSING_A",
        seg_records=[seg_by_id["C1532_SEG002"]],
        source_meta=source_meta,
        fusion_beat=closing_fb,
        p5_take=take_by_id.get("TAKE_C1532_04"),
        standard=standard,
        cfg=cfg,
        timeline_cursor_f=cursor,
        parent_semantic_beat_id="SEM_GRP_BEAT_CLOSING_01_04",
        path_tag="PATH_A_C1532",
        extra_evidence_ids=["TAKE_C1532_04", "TAKE_C1532_07"],
        extra_conflicts=closing_conflicts,
        extra_notes=[
            "مسیر A فقط یک کاندیدا است؛ اختلاف امتیاز با TAKE_C1532_07 (f589–727, «صحنت کمه») تنها 1.82 امتیاز است (CONF_004).",
            "در بازرسی تک‌فریم، TAKE_C1532_07 (f0658) لبخند گرم‌تری دارد (CONF_020).",
            "جسم تیره (لپ‌تاپ/پایه) در پایین راست C1532 وجود دارد (CONF_019).",
            "ترکیب صوت C1532 با تصویر C1534 تا تأیید هم‌ارزی، زمان‌بندی و لب‌خوانی (UNKNOWN) مسدود است.",
        ],
    )

    # Path B: C1534 closing take (TAKE_C1534_08 — cleaner lower frame, sharper face, 14 F0 ceiling hits!).
    beat_8b, _ = _build_single_beat(
        beat_id="BP_08B", spec_key="C1534_CLOSING_B",
        seg_records=[seg_by_id["C1534_SEG002"]],
        source_meta=source_meta,
        fusion_beat=closing_fb,
        p5_take=take_by_id.get("TAKE_C1534_08"),
        standard=standard,
        cfg=cfg,
        timeline_cursor_f=cursor,
        parent_semantic_beat_id="SEM_GRP_BEAT_CLOSING_01_04",
        path_tag="PATH_B_C1534",
        extra_evidence_ids=["TAKE_C1534_08"],
        extra_conflicts=closing_conflicts,
        extra_notes=[
            "مسیر B فقط یک کاندیدا است؛ تصویر پروکسی تمیزتر بدون جسم تیره و وضوح چهره بالاتر (1676.93).",
            "14 فریم برخورد F0 به سقف ۵۰۰ هرتز فاز ۴ (CONF_009) نیازمند بررسی شنیداری است.",
            "دنبالهٔ مشکوک «شاید» (C1534_SEG003, f181–188) خارج از بازهٔ پیشنهادی نگه داشته شده است.",
            "ترکیب صوت C1532 با تصویر C1534 تا تأیید هم‌ارزی، زمان‌بندی و لب‌خوانی (UNKNOWN) مسدود است.",
        ],
    )

    path_a = [*common_beats, beat_8a]
    path_b = [*common_beats, beat_8b]

    # Explicit decision register recording EVERY proposal & exclusion (applied=false everywhere).
    decision_register = [
        {
            "decision_id": "DEC_001",
            "scope": "PATH_AB_CLOSING_SELECTION",
            "status": "OPEN_NEEDS_HUMAN_CHOICE",
            "options": ["PATH_A_C1532 (TAKE_C1532_04)", "PATH_A_ALT_C1532_07 (TAKE_C1532_07, f589–727)", "PATH_B_C1534 (TAKE_C1534_08)"],
            "blocking_conflicts": ["CONF_004", "CONF_005", "CONF_007", "CONF_008"],
            "applied": False,
            "reason": "اختلاف 1.82 امتیاز، تفاوت واژگانی «برای تیمه» و «صحنت کمه»، و لب‌خوانی UNKNOWN انتخاب خودکار را ممنوع می‌کنند.",
        },
        {
            "decision_id": "DEC_002",
            "scope": "HYBRID_AUDIO_VIDEO_COMBO",
            "status": "BLOCKED_PENDING_VERIFICATION",
            "proposed_combo": "audio:TAKE_C1532_04 + video:TAKE_C1534_08",
            "required_gates": ["content_equivalence_verified_by_human", "exact_duration_and_timing_alignment", "lip_sync_feasibility_verified"],
            "applied": False,
            "reason": "تا تأیید هم‌ارزی، تایمینگ و لب‌خوانی مجاز نیست (MHT-01-01).",
        },
        {
            "decision_id": "DEC_003",
            "scope": "EXCLUDE_CREW_COUNTDOWN_C1532",
            "target_segments": ["C1532_SEG004", "C1532_SEG005"],
            "status": "PROPOSAL_EXCLUDE_PENDING_REVIEW",
            "applied": False,
            "reason": "شمارش/دستور تکرار فیلم‌بردار (CD_C1532_01؛ گوینده UNKNOWN).",
        },
        {
            "decision_id": "DEC_004",
            "scope": "EXCLUDE_CREW_COUNTDOWN_AND_TAIL_C1534",
            "target_segments": ["C1534_SEG001", "C1534_SEG003"],
            "status": "PROPOSAL_EXCLUDE_PENDING_REVIEW",
            "applied": False,
            "reason": "شمارش «یک» ابتدایی (CD_C1534_02) و دنبالهٔ مشکوک «شاید» انتهایی (SUSP_C1534_001).",
        },
        {
            "decision_id": "DEC_005",
            "scope": "EXCLUDE_CORRECTION_AND_RESTART_C1532",
            "target_segments": ["C1532_SEG003", "C1532_SEG006"],
            "status": "PROPOSAL_EXCLUDE_PENDING_REVIEW",
            "applied": False,
            "reason": "تکهٔ اصلاح واژه («فقط سهنه تیمه») و شروع مجدد ناقص («این دعوت دقیقاً برای»).",
        },
        {
            "decision_id": "DEC_006",
            "scope": "MUSIC_AND_4K_PENDING",
            "status": "NOT_ASSESSED_MISSING_ASSET",
            "applied": False,
            "reason": "فایل موسیقی مجاز کاربر (MHT-10-05) و فایل‌های اصلی 4K (برای رنگ/کلیپینگ نهایی) هنوز اضافه نشده‌اند.",
        },
        {
            "decision_id": "DEC_007",
            "scope": "SHIN_MANDATORY_EXCLUSIONS",
            "status": "ENFORCED_IN_PROPOSAL",
            "applied": False,
            "reason": "عدم استفاده از Eye Tracker، 3D Camera Tracker و پیکان طبق MHT-04-04، MHT-05-07 و MHT-12-02.",
        },
    ]

    return common_beats, path_a, path_b, decision_register
