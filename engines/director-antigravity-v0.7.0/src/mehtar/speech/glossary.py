"""Proposal-only Persian brand & colloquial glossary engine.

Invariant: NEVER mutates `text_raw`, NEVER deletes words, and NEVER alters word
timestamps. All suggested corrections are emitted with status
`PROPOSED_PENDING_REVIEW` and full provenance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .persian_text import normalize_persian_display


def load_glossary(glossary_path: Path) -> dict[str, Any]:
    return yaml.safe_load(glossary_path.read_text(encoding="utf-8"))


def suggest_glossary_corrections(
    *,
    source_id: str,
    text_raw: str,
    text_display_plain: str,
    glossary: dict[str, Any],
    start_sec: float | None = None,
    end_sec: float | None = None,
    start_frame: int | None = None,
    end_frame_exclusive: int | None = None,
    segment_id: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Generate non-destructive display suggestions and correction log entries."""
    suggested = text_display_plain
    proposals: list[dict[str, Any]] = []

    for entry in glossary.get("entries") or []:
        canonical = str(entry["canonical"])
        rule_id = str(entry["rule_id"])
        authority = str(entry.get("source_authority", "unspecified"))
        context_hint = str(entry.get("context_hint", ""))
        for variant in entry.get("variants") or []:
            var_s = str(variant)
            if var_s and var_s in suggested:
                if var_s == canonical:
                    # Flag proper names for human verification even if spelling matches.
                    if "NEEDS_HUMAN_VERIFICATION" in authority:
                        proposals.append(
                            {
                                "source_id": source_id,
                                "segment_id": segment_id,
                                "start_sec": start_sec,
                                "end_sec": end_sec,
                                "start_frame": start_frame,
                                "end_frame_exclusive": end_frame_exclusive,
                                "rule_id": rule_id,
                                "source_authority": authority,
                                "raw_matched": var_s,
                                "suggested_display": canonical,
                                "change_type": "VERIFY_PROPER_NOUN",
                                "context_hint": context_hint,
                                "status": "PROPOSED_PENDING_REVIEW",
                            }
                        )
                    continue
                # Avoid replacing a substring that is already inside the canonical target.
                if canonical in suggested and var_s in canonical:
                    continue
                suggested = suggested.replace(var_s, canonical)
                proposals.append(
                    {
                        "source_id": source_id,
                        "segment_id": segment_id,
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "start_frame": start_frame,
                        "end_frame_exclusive": end_frame_exclusive,
                        "rule_id": rule_id,
                        "source_authority": authority,
                        "raw_matched": var_s,
                        "suggested_display": canonical,
                        "change_type": "DISPLAY_SUGGESTION_ONLY",
                        "context_hint": context_hint,
                        "status": "PROPOSED_PENDING_REVIEW",
                    }
                )
    return suggested, proposals


def apply_glossary_to_segments(
    segments: list[dict[str, Any]],
    glossary_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Attach `text_display_suggested` and return full proposal log without altering raw."""
    glossary = load_glossary(glossary_path)
    out_segs: list[dict[str, Any]] = []
    all_proposals: list[dict[str, Any]] = []
    for seg in segments:
        plain_disp = normalize_persian_display(seg.get("text_raw") or "", use_persian_digits=True)
        sugg, props = suggest_glossary_corrections(
            source_id=seg["source_id"],
            text_raw=seg.get("text_raw") or "",
            text_display_plain=plain_disp,
            glossary=glossary,
            start_sec=seg.get("start_sec"),
            end_sec=seg.get("end_sec"),
            start_frame=seg.get("start_frame"),
            end_frame_exclusive=seg.get("end_frame_exclusive"),
            segment_id=seg.get("segment_id"),
        )
        out_segs.append(
            {
                **seg,
                "text_display": plain_disp,
                "text_display_suggested": sugg,
                "glossary_proposal_count": len(props),
            }
        )
        all_proposals.extend(props)
    return out_segs, all_proposals
