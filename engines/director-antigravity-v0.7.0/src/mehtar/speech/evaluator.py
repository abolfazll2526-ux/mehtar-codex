"""Human-reference speech accuracy evaluator (WER, CER, median/P95 word boundary error).

Honesty invariant:
- When human-verified columns in `ground_truth_review.csv` are blank, ALL metrics
  return `NOT_ASSESSED`. Inter-model differences are NEVER reported as true WER/CER.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .persian_text import compute_cer, compute_wer


def evaluate_against_human_csv(
    review_csv_path: Path,
    target_median_ms: float = 80.0,
    target_p95_ms: float = 200.0,
) -> dict[str, Any]:
    if not review_csv_path.exists():
        raise FileNotFoundError(f"Review CSV not found: {review_csv_path}")

    with review_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    annotated_text_rows = [
        r
        for r in rows
        if (r.get("item_type") in {"speech_segment", "word"})
        and (r.get("human_text_verified") or "").strip()
    ]
    start_errs_ms: list[float] = []
    end_errs_ms: list[float] = []
    for r in rows:
        hs = (r.get("human_start_ms_verified") or "").strip()
        he = (r.get("human_end_ms_verified") or "").strip()
        if hs:
            start_errs_ms.append(abs(float(hs) - float(r["start_sec"]) * 1000.0))
        if he:
            end_errs_ms.append(abs(float(he) - float(r["end_sec"]) * 1000.0))

    if not annotated_text_rows and not start_errs_ms and not end_errs_ms:
        return {
            "status": "NOT_ASSESSED",
            "reason": "No human-verified text or timestamps found in review CSV.",
            "total_csv_rows": len(rows),
            "annotated_text_rows": 0,
            "annotated_boundary_rows": 0,
            "wer_fa": "NOT_ASSESSED",
            "cer_fa": "NOT_ASSESSED",
            "median_start_error_ms": "NOT_ASSESSED",
            "p95_start_error_ms": "NOT_ASSESSED",
            "median_end_error_ms": "NOT_ASSESSED",
            "p95_end_error_ms": "NOT_ASSESSED",
            "meets_target_median_80ms": "NOT_ASSESSED",
            "meets_target_p95_200ms": "NOT_ASSESSED",
        }

    wer_val: float | str = "NOT_ASSESSED"
    cer_val: float | str = "NOT_ASSESSED"
    if annotated_text_rows:
        ref_joined = " ".join((r["human_text_verified"]).strip() for r in annotated_text_rows)
        hyp_joined = " ".join((r.get("asr_text_raw") or "").strip() for r in annotated_text_rows)
        wer_val = compute_wer(ref_joined, hyp_joined)
        cer_val = compute_cer(ref_joined, hyp_joined)

    med_s: float | str = "NOT_ASSESSED"
    p95_s: float | str = "NOT_ASSESSED"
    med_e: float | str = "NOT_ASSESSED"
    p95_e: float | str = "NOT_ASSESSED"
    meets_med: bool | str = "NOT_ASSESSED"
    meets_p95: bool | str = "NOT_ASSESSED"
    if start_errs_ms:
        arr_s = np.array(start_errs_ms, dtype=np.float64)
        med_s = round(float(np.median(arr_s)), 2)
        p95_s = round(float(np.percentile(arr_s, 95)), 2)
    if end_errs_ms:
        arr_e = np.array(end_errs_ms, dtype=np.float64)
        med_e = round(float(np.median(arr_e)), 2)
        p95_e = round(float(np.percentile(arr_e, 95)), 2)
    if start_errs_ms or end_errs_ms:
        combined = np.array(start_errs_ms + end_errs_ms, dtype=np.float64)
        comb_med = float(np.median(combined))
        comb_p95 = float(np.percentile(combined, 95))
        meets_med = comb_med <= target_median_ms
        meets_p95 = comb_p95 <= target_p95_ms

    return {
        "status": "ASSESSED_FROM_HUMAN_REFERENCE",
        "total_csv_rows": len(rows),
        "annotated_text_rows": len(annotated_text_rows),
        "annotated_boundary_rows": max(len(start_errs_ms), len(end_errs_ms)),
        "wer_fa": wer_val,
        "cer_fa": cer_val,
        "median_start_error_ms": med_s,
        "p95_start_error_ms": p95_s,
        "median_end_error_ms": med_e,
        "p95_end_error_ms": p95_e,
        "target_median_word_err_ms": target_median_ms,
        "target_p95_word_err_ms": target_p95_ms,
        "meets_target_median_80ms": meets_med,
        "meets_target_p95_200ms": meets_p95,
    }
