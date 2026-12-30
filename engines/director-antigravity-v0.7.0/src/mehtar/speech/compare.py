"""Three-way raw ASR comparison (Small vs Medium vs Large-v3) without blind merging."""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .evidence import extract_wav_snippet
from .frame_mapper import SourceFrameMap
from .persian_text import ZWNJ, normalize_for_metric


def _norm_tok(word: str) -> str:
    return normalize_for_metric(word.replace(ZWNJ, "")).replace(" ", "")


def _slice_words_in_span(words: list[dict[str, Any]], start_sec: float, end_sec: float, pad_sec: float = 0.08) -> list[dict[str, Any]]:
    lo = start_sec - pad_sec
    hi = end_sec + pad_sec
    return [
        w
        for w in words
        if w.get("start_sec") is not None
        and w.get("end_sec") is not None
        and float(w["end_sec"]) >= lo
        and float(w["start_sec"]) <= hi
    ]


def compare_three_models_for_source(
    *,
    source_id: str,
    small_words: list[dict[str, Any]],
    medium_words: list[dict[str, Any]],
    large_words: list[dict[str, Any]] | None,
    fmap: SourceFrameMap,
    wav_path: Path,
    audio_out_dir: Path,
    snippet_pad_ms: float = 400.0,
) -> list[dict[str, Any]]:
    """Anchor on Medium (provisional baseline) and capture every raw disagreement span.

    NEVER rewrites words or labels disagreement as 'true error' (no human GT yet).
    """
    anchor = medium_words
    anchor_norm = [_norm_tok(w["text_raw"]) for w in anchor]
    small_norm = [_norm_tok(w["text_raw"]) for w in small_words]
    large_norm = [_norm_tok(w["text_raw"]) for w in large_words] if large_words is not None else None

    spans: list[tuple[int, int, str]] = []

    def _collect_diff_indices(other_norm: list[str], label: str) -> None:
        sm = SequenceMatcher(a=anchor_norm, b=other_norm, autojunk=False)
        for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            spans.append((i1, i2, label))

    _collect_diff_indices(small_norm, "small_diff")
    if large_norm is not None:
        _collect_diff_indices(large_norm, "large_diff")

    if not spans:
        return []

    # Merge overlapping anchor token intervals cleanly so each disagreement has 1 audio clip.
    spans.sort(key=lambda x: (x[0], x[1]))
    merged: list[list[Any]] = []
    for i1, i2, lbl in spans:
        # Insertions at anchor index i1 expand to nearest word for valid timestamping.
        eff_s = max(0, min(len(anchor) - 1, i1))
        eff_e = max(eff_s + 1, min(len(anchor), i2 if i2 > i1 else i1 + 1))
        if merged and eff_s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], eff_e)
            merged[-1][2].add(lbl)
        else:
            merged.append([eff_s, eff_e, {lbl}])

    disagreements: list[dict[str, Any]] = []
    for idx, (s_i, e_i, labels) in enumerate(merged, start=1):
        med_slice = anchor[s_i:e_i]
        t_start = min(float(w["start_sec"]) for w in med_slice)
        t_end = max(float(w["end_sec"]) for w in med_slice)

        sm_slice = _slice_words_in_span(small_words, t_start, t_end, pad_sec=0.12)
        lg_slice = _slice_words_in_span(large_words, t_start, t_end, pad_sec=0.12) if large_words is not None else []

        med_txt = " ".join(w["text_raw"] for w in med_slice).strip()
        sm_txt = " ".join(w["text_raw"] for w in sm_slice).strip()
        lg_txt = " ".join(w["text_raw"] for w in lg_slice).strip() if large_words is not None else None

        med_n = _norm_tok(med_txt)
        sm_n = _norm_tok(sm_txt)
        lg_n = _norm_tok(lg_txt) if lg_txt is not None else None

        if lg_n is None:
            pattern = "MEDIUM_NE_SMALL_LARGE_NOT_RUN"
        elif sm_n == med_n == lg_n:
            pattern = "BOUNDARY_OR_CONTEXT_OFFSET_ONLY"
        elif med_n == lg_n != sm_n:
            pattern = "MEDIUM_EQ_LARGE_NE_SMALL"
        elif sm_n == med_n != lg_n:
            pattern = "SMALL_EQ_MEDIUM_NE_LARGE"
        elif sm_n == lg_n != med_n:
            pattern = "SMALL_EQ_LARGE_NE_MEDIUM"
        else:
            pattern = "ALL_THREE_DIFFER"

        tb = fmap.span_to_timebase(t_start, t_end)
        did = f"DIFF_{source_id}_{idx:03d}"
        wav_meta = extract_wav_snippet(
            wav_path,
            audio_out_dir / f"{did}.wav",
            t_start,
            t_end,
            pad_ms=snippet_pad_ms,
        )
        disagreements.append(
            {
                "disagreement_id": did,
                "source_id": source_id,
                **tb,
                "small_text": sm_txt,
                "medium_text": med_txt,
                "large_text": lg_txt,
                "agreement_pattern": pattern,
                "diff_triggers": sorted(labels),
                "evidence_audio_path": wav_meta["audio_evidence_path"],
                "snippet_start_sec": wav_meta["snippet_start_sec"],
                "snippet_end_sec": wav_meta["snippet_end_sec"],
                "note": "Inter-model disagreement only; NOT labeled as true error until human review.",
                "review_status": "PENDING_REVIEW",
            }
        )
    return disagreements
