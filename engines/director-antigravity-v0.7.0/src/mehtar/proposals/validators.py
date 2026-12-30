"""Strict negative/adversarial validators for Phase 7 edit proposals and timelines."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from ..takes.text_norm import extract_critical_facts, normalize_persian_for_match


def validate_edit_proposal(
    *,
    beats: list[dict[str, Any]],
    source_meta: dict[str, dict[str, Any]],
    conflicts: list[dict[str, Any]],
    required_complementary_sources: set[str],
    allow_hybrid_without_lipsync: bool = False,
) -> list[dict[str, Any]]:
    """Validate a candidate edit sequence against all 12 adversarial failure modes."""
    violations: list[dict[str, Any]] = []
    blocking_conflict_ids = {c["conflict_id"] for c in conflicts if c.get("blocks_auto_selection")}

    def add_v(code: str, beat_id: str | None, detail: str) -> None:
        violations.append({"code": code, "beat_id": beat_id, "detail": detail})

    present_sources: set[str] = set()
    closing_indices: list[int] = []
    body_or_cta_indices: list[int] = []
    prev_timeline_end: int = 0

    for idx, b in enumerate(beats):
        bid = b.get("beat_id", f"IDX_{idx}")
        sid = b.get("source_id")
        present_sources.add(str(sid))
        meta = source_meta.get(str(sid))
        if meta is None:
            add_v("MISSING_SOURCE_METADATA", bid, f"Unknown source_id: {sid}")
            continue

        sf = b.get("start_frame")
        ef = b.get("end_frame_exclusive")
        avail_f = int(meta["frame_count"])
        exp_fps = str(meta["fps_rational"])

        # 1. Range outside source bounds
        if sf is None or ef is None or int(sf) < 0 or int(ef) <= int(sf) or int(ef) > avail_f:
            add_v("OUT_OF_SOURCE_RANGE", bid, f"Frame range [{sf}, {ef}) outside [0, {avail_f}).")

        # 2. Negative PTS
        s_pts, e_pts = b.get("start_pts"), b.get("end_pts")
        if (s_pts is not None and int(s_pts) < 0) or (e_pts is not None and int(e_pts) < 0):
            add_v("NEGATIVE_PTS_DETECTED", bid, f"Signed negative PTS [{s_pts}, {e_pts}) disallowed in cut proposal.")

        # 3. FPS mismatch
        if b.get("fps_rational") and str(b["fps_rational"]) != exp_fps:
            add_v("FPS_MISMATCH", bid, f"Beat fps {b['fps_rational']} != source fps {exp_fps}.")
        else:
            try:
                if Fraction(str(b.get("fps_rational", exp_fps))) != Fraction(exp_fps):
                    add_v("FPS_MISMATCH", bid, f"Rational fps mismatch vs {exp_fps}.")
            except (ValueError, ZeroDivisionError):
                add_v("FPS_MISMATCH", bid, f"Invalid fps_rational: {b.get('fps_rational')}.")

        # 4. Unintended timeline overlap if master timeline coordinates supplied
        tl_in, tl_out = b.get("timeline_in_frame"), b.get("timeline_out_frame_exclusive")
        if tl_in is not None and tl_out is not None:
            if int(tl_in) < prev_timeline_end and not b.get("intentional_j_l_overlap"):
                add_v("TIMELINE_OVERLAP", bid, f"timeline_in_frame={tl_in} overlaps previous end={prev_timeline_end}.")
            if int(tl_out) <= int(tl_in):
                add_v("INVALID_TIMELINE_RANGE", bid, f"timeline range [{tl_in}, {tl_out}) invalid.")
            prev_timeline_end = max(prev_timeline_end, int(tl_out))

        # 5. Track dialogue ordering (Shin closing phrase must be AFTER body/CTA!)
        norm_txt = normalize_persian_for_match(b.get("spoken_text", ""), apply_asr_phonetic_hints=True)
        if "زبون خنده" in norm_txt or b.get("role") == "CLOSING_PAYOFF":
            closing_indices.append(idx)
        elif b.get("role") in {"HOOK", "PROBLEM_STATEMENT", "FOUNDER_INTRO_BRIDGE", "EXAMPLE", "EXPLANATION", "CTA"}:
            body_or_cta_indices.append(idx)

        # 6. Word/number mismatch between spoken_text and approved_display_text / caption_text
        cap_txt = b.get("caption_text_proposed")
        if cap_txt:
            f_spk = extract_critical_facts(b.get("spoken_text", ""))
            f_cap = extract_critical_facts(cap_txt)
            if sorted(f_spk["numbers_normalized_sequence"]) != sorted(f_cap["numbers_normalized_sequence"]):
                add_v("NUMBER_OR_FACT_MISMATCH", bid, f"Spoken numbers {f_spk['numbers_normalized_sequence']} != caption {f_cap['numbers_normalized_sequence']}.")

        # 8. Definitive selection from open blocking conflict
        beat_conf_ids = set(b.get("conflicts", []))
        if (b.get("applied") is True or b.get("final_selected") is True) and (beat_conf_ids & blocking_conflict_ids):
            add_v("DEFINITIVE_SELECTION_WITH_OPEN_CONFLICT", bid, f"Cannot apply/finalize beat with open blocking conflict(s): {sorted(beat_conf_ids & blocking_conflict_ids)}.")

        # 9. Hybrid audio/video from different takes with unknown lip-sync
        aud_src = b.get("audio_source_id", sid)
        vid_src = b.get("video_source_id", sid)
        if aud_src != vid_src and b.get("lip_sync_feasibility") != "VERIFIED" and not allow_hybrid_without_lipsync:
            add_v("HYBRID_LIP_SYNC_UNKNOWN", bid, f"Audio from {aud_src} + video from {vid_src} blocked while lip_sync={b.get('lip_sync_feasibility')}.")

        # 10. Missing witness evidence
        if not b.get("evidence_ids"):
            add_v("MISSING_EVIDENCE_WITNESS", bid, "Beat has zero evidence_ids.")

        # 11. Transition exceeding available source head/tail handle frames
        trans = b.get("transition_proposal") or {}
        req_head = int(trans.get("required_head_handle_frames", 0))
        req_tail = int(trans.get("required_tail_handle_frames", 0))
        if sf is not None and ef is not None and ef <= avail_f and sf >= 0:
            head_avail = int(sf)
            tail_avail = avail_f - int(ef)
            if req_head > head_avail:
                add_v("TRANSITION_EXCEEDS_HEAD_HANDLE", bid, f"Need {req_head}f head handle, only {head_avail}f available.")
            if req_tail > tail_avail:
                add_v("TRANSITION_EXCEEDS_TAIL_HANDLE", bid, f"Need {req_tail}f tail handle, only {tail_avail}f available.")

        # 12. Shin mandatory constraint violations (MHT-04-04, MHT-05-07, MHT-12-02)
        tech = b.get("shin_constraint_flags") or {}
        if tech.get("eye_tracker_enabled"):
            add_v("SHIN_FORBIDDEN_EYE_TRACKER", bid, "Eye tracker forbidden on Shin reel (MHT-04-04 / MHT-12-02).")
        if tech.get("camera_tracker_3d_enabled"):
            add_v("SHIN_FORBIDDEN_3D_CAMERA_TRACKER", bid, "3D Camera Tracker forbidden on Shin reel (MHT-04-04 / MHT-12-02).")
        if tech.get("arrows_used"):
            add_v("SHIN_FORBIDDEN_ARROWS", bid, "Arrows forbidden on Shin reel (MHT-05-07 / brief).")

    # 5b. Ordering violation check
    if closing_indices and body_or_cta_indices:
        if min(closing_indices) < max(body_or_cta_indices):
            add_v("WRONG_DIALOGUE_ORDER_CLOSING_EARLY", beats[min(closing_indices)].get("beat_id"), "Closing phrase 'زبون خنده بچه‌ها رو بلدی' placed before body/CTA beat (violates MHT-12-02).")

    # 7. Complementary unique beat dropped
    missing_comp = required_complementary_sources - present_sources
    for ms in sorted(missing_comp):
        add_v("COMPLEMENTARY_BEAT_DELETED", None, f"Complementary unique source beat missing from proposal: {ms}.")

    return violations
