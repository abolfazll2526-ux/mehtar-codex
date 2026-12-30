"""Candidate semantic beat mapping protecting numbers, brands, and technical facts.

Never emits definitive semantic labels when ASR is uncertain or unverified:
returns `possible_roles` + `label_certainty: CANDIDATE_NOT_VERIFIED` + explicit reason.
"""

from __future__ import annotations

from typing import Any

from ..takes.text_norm import extract_critical_facts, normalize_persian_for_match

# Cue rules strictly candidate-level (Persian rhetorical markers -> possible beat roles).
_ROLE_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("HOOK", ("خیلی از", "مربی های", "دلشون پر از", "ایده و شوق")),
    ("PROBLEM_STATEMENT", ("اما هنر", "مثل چراغیه", "پشت در", "بسته مونده", "نه دیده", "نه به بچه ها")),
    ("FOUNDER_INTRO_BRIDGE", ("پریا محمدی", "مؤسس", "موسس", "خانه بازی شین")),
    ("EXAMPLE", ("کمپ تابستونه", "استقبال عالی", "برگزار شد")),
    ("EXPLANATION", ("سفره شادی", "پهنش کنیم", "فعال حوزه کودک", "رزومه")),
    ("CTA", ("همین الان", "رزومت", "دایرکت", "برای ما بفرست")),
    ("CLOSING_PAYOFF", ("این دعوت", "دقیقا برای تو", "زبون خنده", "صحنت کمه")),
    ("EMPHASIS_POINT", ("دقیقا", "فقط", "همین الان", "هیچ")),
)


def classify_semantic_beat_candidates(
    *,
    raw_text: str,
    disagreement_count: int,
    take_category: str,
    brief_beat_match: dict[str, Any] | None,
    brand_terms: list[str],
) -> dict[str, Any]:
    """Return candidate semantic roles and protected critical facts (never definitive when uncertain)."""
    norm = normalize_persian_for_match(raw_text, apply_asr_phonetic_hints=True)
    facts = extract_critical_facts(raw_text, brand_terms=brand_terms)

    matched_roles: list[dict[str, Any]] = []
    for role, phrases in _ROLE_CUES:
        hits = [p for p in phrases if normalize_persian_for_match(p, apply_asr_phonetic_hints=True) in norm]
        if hits:
            matched_roles.append({"role": role, "matched_cues": hits})

    if take_category in {"NON_TAKE_CREW_CUE"}:
        return {
            "primary_candidate_role": "NON_TAKE_CREW_CUE",
            "possible_roles": ["NON_TAKE_CREW_CUE"],
            "role_evidence": [],
            "label_certainty": "CANDIDATE_NOT_VERIFIED",
            "semantic_accuracy_status": "NOT_ASSESSED",
            "uncertainty_reason": "Crew cue / countdown isolated; requires listening to confirm speaker identity (UNKNOWN).",
            "critical_facts_protected": facts,
        }

    if not matched_roles:
        return {
            "primary_candidate_role": "UNKNOWN_OR_UNVERIFIED",
            "possible_roles": ["EXPLANATION", "UNKNOWN_OR_UNVERIFIED"],
            "role_evidence": [],
            "label_certainty": "UNKNOWN",
            "semantic_accuracy_status": "NOT_ASSESSED",
            "uncertainty_reason": "No strong rhetorical cue matched in unverified ASR text.",
            "critical_facts_protected": facts,
        }

    possible = [m["role"] for m in matched_roles]
    reasons: list[str] = ["ASR text is unverified; semantic role is strictly a candidate pending human review."]
    if disagreement_count > 0:
        reasons.append(f"{disagreement_count} overlapping 3-way ASR disagreements weaken textual certainty.")
    if brief_beat_match and brief_beat_match.get("match_status") == "MATCHED_BRIEF_BEAT":
        reasons.append(f"Partially aligns with creative brief section 3 beat {brief_beat_match.get('beat_id')} (brief is data, not full script).")
    else:
        reasons.append("Absent from creative brief section 3; scenario alignment remains NOT_ASSESSED.")

    # Priority order when multiple rhetorical layers coexist inside one utterance (e.g., C1517 has HOOK + PROBLEM_STATEMENT).
    primary = possible[0]
    if "CLOSING_PAYOFF" in possible:
        primary = "CLOSING_PAYOFF"
    elif "CTA" in possible:
        primary = "CTA"
    elif "HOOK" in possible:
        primary = "HOOK"

    return {
        "primary_candidate_role": primary,
        "possible_roles": possible,
        "role_evidence": matched_roles,
        "label_certainty": "CANDIDATE_NOT_VERIFIED",
        "semantic_accuracy_status": "NOT_ASSESSED",
        "uncertainty_reason": " ".join(reasons),
        "critical_facts_protected": facts,
    }


def build_semantic_beats_from_groups(
    *,
    ranked_groups: list[dict[str, Any]],
    raw_3way_by_source: dict[str, dict[str, Any]],
    brand_terms: list[str],
    reference_origin: str,
) -> list[dict[str, Any]]:
    """Build ordered semantic beat candidates preserving all complementary beats and closing alternatives."""
    beats: list[dict[str, Any]] = []
    order_hint = {"HOOK": 1, "PROBLEM_STATEMENT": 2, "FOUNDER_INTRO_BRIDGE": 3, "EXAMPLE": 4, "EXPLANATION": 5, "CTA": 6, "CLOSING_PAYOFF": 7}

    for g in ranked_groups:
        gid = g["group_id"]
        takes = g.get("ranking", [])
        if not takes:
            continue
        rep_text = " ".join(t.get("text_raw", "") for t in takes if t.get("take_category") not in {"WORD_CORRECTION", "RESTART"})[:500]
        if not rep_text.strip():
            rep_text = takes[0].get("text_raw", "")
        max_dis = max(int(t.get("observations", {}).get("content_obs", {}).get("disagreement_count", 0)) for t in takes)
        sem = classify_semantic_beat_candidates(
            raw_text=rep_text,
            disagreement_count=max_dis,
            take_category=takes[0].get("take_category", "UNKNOWN"),
            brief_beat_match=g.get("reference_beat"),
            brand_terms=brand_terms,
        )
        # Collect distinct text candidates across ASR hypotheses (unverified raw preserved!).
        src_ids = sorted({t["source_id"] for t in takes})
        asr_3way_refs = {
            sid: {
                k: v for k, v in (raw_3way_by_source.get(sid) or {}).items()
                if isinstance(v, str) or isinstance(v, dict)
            }
            for sid in src_ids
        }

        beats.append(
            {
                "beat_id": f"SEM_{gid}",
                "group_id": gid,
                "source_ids": src_ids,
                "is_complementary_unique": bool(g.get("is_complementary_unique")),
                "narrative_order_hint_unverified": order_hint.get(sem["primary_candidate_role"], 99),
                "position_constraint": (g.get("reference_beat") or {}).get("expected_position"),
                "reference_origin": reference_origin,
                "semantic_classification": sem,
                "text_candidates_count": len(takes),
                "asr_3way_source_snapshots": asr_3way_refs,
                "scenario_alignment_status": (g.get("reference_beat") or {}).get("match_status", "NOT_ASSESSED"),
                "take_ids": [t["take_id"] for t in takes],
                "applied": False,
                "human_verified": False,
            }
        )

    beats.sort(key=lambda b: (b["narrative_order_hint_unverified"], b["beat_id"]))
    return beats
