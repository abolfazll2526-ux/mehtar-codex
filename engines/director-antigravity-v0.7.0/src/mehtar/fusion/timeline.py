"""Unified rational-timebase evidence timeline builder (supports VFR/FPS diff, negative PTS, incomplete spans)."""

from __future__ import annotations

from fractions import Fraction
from typing import Any


def _parse_frac(val: Any) -> Fraction | None:
    if val is None:
        return None
    if isinstance(val, Fraction):
        return val
    s = str(val).strip()
    if not s:
        return None
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def normalize_event_timebase(
    rec: dict[str, Any],
    *,
    source_id: str,
    modality: str,
    event_type: str,
    event_id: str,
    expected_fps_rational: str | None = None,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach exact timebase verification without clamping negative PTS or faking missing bounds."""
    s_sec = rec.get("start_sec")
    e_sec = rec.get("end_sec")
    sf = rec.get("start_frame")
    ef = rec.get("end_frame_exclusive")
    s_pts = rec.get("start_pts")
    e_pts = rec.get("end_pts")
    tb_str = rec.get("time_base")
    fps_str = rec.get("fps_rational")

    issues: list[str] = []
    tb_frac = _parse_frac(tb_str)
    fps_frac = _parse_frac(fps_str)
    exp_fps_frac = _parse_frac(expected_fps_rational)

    if tb_frac is None or tb_frac <= 0:
        issues.append("missing_or_invalid_time_base")
    if s_sec is None or e_sec is None:
        issues.append("incomplete_seconds_span")
    elif float(e_sec) <= float(s_sec):
        issues.append("non_positive_duration_sec")
    if sf is None or ef is None:
        issues.append("incomplete_frame_span")
    elif int(ef) <= int(sf):
        issues.append("non_positive_frame_span")

    has_negative_pts = False
    if (s_pts is not None and int(s_pts) < 0) or (e_pts is not None and int(e_pts) < 0):
        has_negative_pts = True
        issues.append("negative_pts_preserved_signed")
    if (s_sec is not None and float(s_sec) < 0.0) or (e_sec is not None and float(e_sec) < 0.0):
        issues.append("negative_sec_timestamp")

    fps_mismatch = False
    if exp_fps_frac is not None and fps_frac is not None and fps_frac != exp_fps_frac:
        fps_mismatch = True
        issues.append(f"fps_mismatch:{fps_str}!={expected_fps_rational}")

    # Cross-check exact PTS-to-seconds agreement when both time_base and PTS are present.
    pts_sec_drift_ms: float | None = None
    if tb_frac is not None and s_pts is not None and s_sec is not None:
        pts_s_val = float(Fraction(int(s_pts), 1) * tb_frac)
        pts_sec_drift_ms = round(abs(pts_s_val - float(s_sec)) * 1000.0, 3)
        if pts_sec_drift_ms > 20.0:
            issues.append(f"pts_sec_drift_ms:{pts_sec_drift_ms}")

    align_src = rec.get("alignment_status")
    if align_src and str(align_src).upper() not in {"ALIGNED", "OK"}:
        issues.append(f"alignment_status:{align_src}")

    if not issues:
        alignment_certainty = "EXACT_SOURCE_TIMEBASE"
    elif fps_mismatch or "missing_or_invalid_time_base" in issues or "non_positive_duration_sec" in issues:
        alignment_certainty = "UNCERTAIN_TIMEBASE_CONFLICT"
    elif "incomplete_seconds_span" in issues or "incomplete_frame_span" in issues:
        alignment_certainty = "UNCERTAIN_INCOMPLETE_SPAN"
    else:
        alignment_certainty = "UNCERTAIN_ALIGNMENT_CAVEAT"

    return {
        "event_id": event_id,
        "source_id": source_id,
        "modality": modality,
        "event_type": event_type,
        "start_sec": round(float(s_sec), 6) if s_sec is not None else None,
        "end_sec": round(float(e_sec), 6) if e_sec is not None else None,
        "start_pts": int(s_pts) if s_pts is not None else None,
        "end_pts": int(e_pts) if e_pts is not None else None,
        "time_base": tb_str,
        "fps_rational": fps_str,
        "start_frame": int(sf) if sf is not None else None,
        "end_frame_exclusive": int(ef) if ef is not None else None,
        "has_negative_pts": has_negative_pts,
        "fps_mismatch": fps_mismatch,
        "pts_sec_drift_ms": pts_sec_drift_ms,
        "alignment_certainty": alignment_certainty,
        "timebase_issues": issues,
        "speaker_label": "UNKNOWN",
        "applied": False,
        "payload": payload or {},
    }


def compute_overlap_sec(a: dict[str, Any], b: dict[str, Any]) -> tuple[float | None, str]:
    """Return (overlap_seconds_or_None, status) handling different FPS and incomplete spans."""
    if a.get("source_id") != b.get("source_id"):
        return 0.0, "DIFFERENT_SOURCE"
    sa, ea = a.get("start_sec"), a.get("end_sec")
    sb, eb = b.get("start_sec"), b.get("end_sec")
    if sa is None or ea is None or sb is None or eb is None:
        return None, "UNKNOWN_INCOMPLETE_SPAN"
    if float(ea) <= float(sa) or float(eb) <= float(sb):
        return None, "UNKNOWN_INVALID_SPAN"
    ov = max(0.0, min(float(ea), float(eb)) - max(float(sa), float(sb)))
    if ov <= 0.0:
        return 0.0, "NO_OVERLAP"
    fa, fb = _parse_frac(a.get("fps_rational")), _parse_frac(b.get("fps_rational"))
    if fa is not None and fb is not None and fa != fb:
        return round(ov, 6), "PARTIAL_TIMEBASE_FPS_DIFF"
    full_a = max(1e-9, float(ea) - float(sa))
    full_b = max(1e-9, float(eb) - float(sb))
    if ov >= min(full_a, full_b) * 0.99:
        return round(ov, 6), "FULL_CONTAINMENT_OVERLAP"
    return round(ov, 6), "PARTIAL_OVERLAP"


def merge_words_with_source_ids(
    words_phase2: list[dict[str, Any]],
    words_local_aligned: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Pair Phase 2 word metadata (source_id, word_id) with Phase 2.1 local-aligned timestamps."""
    warnings: list[str] = []
    merged: list[dict[str, Any]] = []
    if len(words_phase2) != len(words_local_aligned):
        warnings.append(
            f"word_count_mismatch:phase2={len(words_phase2)}!=phase2_1={len(words_local_aligned)}"
        )
        return words_phase2, warnings

    for idx, (w2, wl) in enumerate(zip(words_phase2, words_local_aligned)):
        if w2.get("text_raw") != wl.get("text_raw"):
            warnings.append(f"word_text_mismatch_at_{idx}:{w2.get('text_raw')}!={wl.get('text_raw')}")
            merged.append({**w2, "timing_merge_status": "FALLBACK_PHASE2_TEXT_MISMATCH"})
            continue
        merged.append(
            {
                **w2,
                "start_sec": wl.get("start_sec", w2.get("start_sec")),
                "end_sec": wl.get("end_sec", w2.get("end_sec")),
                "start_sec_rational": wl.get("start_sec_rational", w2.get("start_sec_rational")),
                "end_sec_rational": wl.get("end_sec_rational", w2.get("end_sec_rational")),
                "start_pts": wl.get("start_pts", w2.get("start_pts")),
                "end_pts": wl.get("end_pts", w2.get("end_pts")),
                "time_base": wl.get("time_base", w2.get("time_base")),
                "fps_rational": wl.get("fps_rational", w2.get("fps_rational")),
                "start_frame": wl.get("start_frame", w2.get("start_frame")),
                "end_frame_exclusive": wl.get("end_frame_exclusive", w2.get("end_frame_exclusive")),
                "alignment_status": wl.get("alignment_status", w2.get("alignment_status")),
                "alignment_score": wl.get("alignment_score", w2.get("alignment_score")),
                "alignment_issue": wl.get("alignment_issue", w2.get("alignment_issue")),
                "timing_source": wl.get("timing_source", w2.get("timing_source")),
                "timing_merge_status": "MERGED_PHASE2_ID_WITH_PHASE2_1_LOCAL_ALIGN",
            }
        )
    return merged, warnings


def build_unified_evidence_timeline(
    *,
    expected_fps_by_source: dict[str, str],
    merged_words: list[dict[str, Any]],
    segments_hardened: list[dict[str, Any]],
    disagreements: list[dict[str, Any]],
    glossary_log: list[dict[str, Any]],
    countdown_audits: list[dict[str, Any]],
    suspicious_tokens: list[dict[str, Any]],
    vision_events: list[dict[str, Any]],
    rhythm_events: list[dict[str, Any]],
    control_windows: list[dict[str, Any]],
    editorial_cues: list[dict[str, Any]],
    take_groups: list[dict[str, Any]],
    non_take_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build single source-timebase timeline linking every Phase 2-5 event."""
    items: list[dict[str, Any]] = []

    for w in merged_words:
        sid = w.get("source_id", "UNKNOWN")
        items.append(
            normalize_event_timebase(
                w, source_id=sid, modality="asr_word", event_type="word_token",
                event_id=w.get("word_id", f"{sid}_W_{w.get('word_index',0)}"),
                expected_fps_rational=expected_fps_by_source.get(sid),
                payload={
                    "text_raw": w.get("text_raw"),
                    "text_display": w.get("text_display"),
                    "confidence": w.get("confidence"),
                    "alignment_status": w.get("alignment_status"),
                    "lexical_flags": w.get("lexical_flags", []),
                    "timing_source": w.get("timing_source"),
                },
            )
        )

    for seg in segments_hardened:
        sid = seg["source_id"]
        items.append(
            normalize_event_timebase(
                seg, source_id=sid, modality="asr_segment", event_type=seg.get("event_type", "speech_segment"),
                event_id=seg["segment_id"], expected_fps_rational=expected_fps_by_source.get(sid),
                payload={
                    "text_raw": seg.get("text_raw"),
                    "text_display": seg.get("text_display"),
                    "text_display_suggested": seg.get("text_display_suggested"),
                    "confidence": seg.get("confidence"),
                    "review_status": seg.get("review_status"),
                },
            )
        )

    for d in disagreements:
        sid = d["source_id"]
        items.append(
            normalize_event_timebase(
                d, source_id=sid, modality="asr_disagreement", event_type="asr_3way_disagreement",
                event_id=d["disagreement_id"], expected_fps_rational=expected_fps_by_source.get(sid),
                payload={
                    "small_text": d.get("small_text"),
                    "medium_text": d.get("medium_text"),
                    "large_text": d.get("large_text"),
                    "agreement_pattern": d.get("agreement_pattern"),
                    "diff_triggers": d.get("diff_triggers", []),
                },
            )
        )

    for idx, g in enumerate(glossary_log, start=1):
        sid = g["source_id"]
        items.append(
            normalize_event_timebase(
                {**g, "time_base": "1/12800", "fps_rational": expected_fps_by_source.get(sid)},
                source_id=sid, modality="glossary_proposal", event_type="glossary_suggestion",
                event_id=f"GLOSS_{sid}_{idx:02d}_{g.get('rule_id','')}",
                expected_fps_rational=expected_fps_by_source.get(sid),
                payload={
                    "raw_matched": g.get("raw_matched"),
                    "suggested_display": g.get("suggested_display"),
                    "status": g.get("status"),
                    "source_authority": g.get("source_authority"),
                },
            )
        )

    for cd in countdown_audits:
        sid = cd["source_id"]
        items.append(
            normalize_event_timebase(
                {
                    **cd,
                    "start_sec": cd.get("target_start_sec"),
                    "end_sec": cd.get("target_end_sec"),
                },
                source_id=sid, modality="crew_audit", event_type="countdown_or_retake_cue",
                event_id=cd["audit_id"], expected_fps_rational=expected_fps_by_source.get(sid),
                payload={
                    "cue_text_medium": cd.get("cue_text_medium"),
                    "large_match": cd.get("large_match"),
                    "overlap_with_other_speech": cd.get("overlap_with_other_speech"),
                    "rms_dbfs": cd.get("rms_dbfs"),
                },
            )
        )

    for st in suspicious_tokens:
        sid = st["source_id"]
        items.append(
            normalize_event_timebase(
                st, source_id=sid, modality="asr_flag", event_type="suspicious_tail_token",
                event_id=st["flag_id"], expected_fps_rational=expected_fps_by_source.get(sid),
                payload={"text_raw": st.get("text_raw"), "confidence": st.get("confidence"), "reason": st.get("reason")},
            )
        )

    for ve in vision_events:
        sid = ve["source_id"]
        items.append(
            normalize_event_timebase(
                ve, source_id=sid, modality="vision", event_type=ve["event_type"],
                event_id=ve["event_id"], expected_fps_rational=expected_fps_by_source.get(sid),
                payload={
                    "editorial_severity": ve.get("editorial_severity"),
                    "confidence": ve.get("confidence"),
                    "observational_only": True,
                    "evidence_frame_index": ve.get("evidence_frame_index"),
                    "details": ve.get("details", {}),
                },
            )
        )

    for pe in rhythm_events:
        sid = pe["source_id"]
        items.append(
            normalize_event_timebase(
                pe, source_id=sid, modality="prosody", event_type=pe["event_type"],
                event_id=pe["event_id"], expected_fps_rational=expected_fps_by_source.get(sid),
                payload={
                    "category": pe.get("category"),
                    "confidence": pe.get("confidence"),
                    "semantic_emphasis_status": pe.get("semantic_emphasis_status", "NOT_ASSESSED"),
                    "emotion_intent_status": pe.get("emotion_intent_status", "NOT_ASSESSED"),
                    "details": pe.get("details", {}),
                },
            )
        )

    for cw in control_windows:
        sid = cw["source_id"]
        items.append(
            normalize_event_timebase(
                cw, source_id=sid, modality="prosody_control", event_type=cw["event_type"],
                event_id=cw["event_id"], expected_fps_rational=expected_fps_by_source.get(sid),
                payload={"category": "control_negative", "details": cw.get("details", {})},
            )
        )

    for cue in editorial_cues:
        sid = cue["source_id"]
        items.append(
            normalize_event_timebase(
                cue, source_id=sid, modality="editorial_cue_proposal", event_type=cue["event_type"],
                event_id=cue["event_id"], expected_fps_rational=expected_fps_by_source.get(sid),
                payload={"confidence": cue.get("confidence"), "editorial_decision": cue.get("editorial_decision"), "details": cue.get("details", {})},
            )
        )

    for grp in take_groups:
        for t in grp.get("takes", []):
            sid = t["source_id"]
            items.append(
                normalize_event_timebase(
                    t, source_id=sid, modality="take_candidate", event_type=t.get("take_category", "UNKNOWN"),
                    event_id=t["take_id"], expected_fps_rational=expected_fps_by_source.get(sid),
                    payload={
                        "group_id": grp["group_id"],
                        "segment_ids": t.get("segment_ids", []),
                        "group_equivalence_status": t.get("group_equivalence_status"),
                        "text_raw": t.get("text_raw"),
                    },
                )
            )

    for nt in non_take_items:
        sid = nt["source_id"]
        items.append(
            normalize_event_timebase(
                nt, source_id=sid, modality="non_take_item", event_type=nt["classification"],
                event_id=f"NT_{nt['item_id']}", expected_fps_rational=expected_fps_by_source.get(sid),
                payload={"reason": nt.get("reason"), "text_raw": nt.get("text_raw")},
            )
        )

    items.sort(
        key=lambda x: (
            x["source_id"],
            x["start_sec"] if x["start_sec"] is not None else -1.0,
            x["end_sec"] if x["end_sec"] is not None else -1.0,
            x["event_id"],
        )
    )

    stats = {
        "total_events": len(items),
        "by_modality": {},
        "by_alignment_certainty": {},
        "negative_pts_count": sum(1 for x in items if x["has_negative_pts"]),
        "fps_mismatch_count": sum(1 for x in items if x["fps_mismatch"]),
        "incomplete_or_uncertain_count": sum(1 for x in items if x["alignment_certainty"] != "EXACT_SOURCE_TIMEBASE"),
    }
    for x in items:
        stats["by_modality"][x["modality"]] = stats["by_modality"].get(x["modality"], 0) + 1
        stats["by_alignment_certainty"][x["alignment_certainty"]] = stats["by_alignment_certainty"].get(x["alignment_certainty"], 0) + 1
    return items, stats
