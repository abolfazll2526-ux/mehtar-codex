"""Human-reference evaluator for Phase 3 vision events (Precision/Recall/boundary ms)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np


def evaluate_vision_human_csv(review_csv_path: Path) -> dict[str, Any]:
    if not review_csv_path.exists():
        raise FileNotFoundError(f"Vision review CSV not found: {review_csv_path}")

    with review_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    labeled = [r for r in rows if (r.get("human_verdict") or "").strip()]
    if not labeled:
        return {
            "status": "NOT_ASSESSED",
            "reason": "No human-verified vision verdicts found in vision_ground_truth_review.csv.",
            "total_csv_rows": len(rows),
            "annotated_rows": 0,
            "precision": "NOT_ASSESSED",
            "recall": "NOT_ASSESSED",
            "f1": "NOT_ASSESSED",
            "median_boundary_error_ms": "NOT_ASSESSED",
            "p95_boundary_error_ms": "NOT_ASSESSED",
        }

    tp = sum(1 for r in labeled if r["human_verdict"].strip().upper() in {"TRUE_POSITIVE", "CONFIRMED", "APPROVE"})
    fp = sum(1 for r in labeled if r["human_verdict"].strip().upper() in {"FALSE_POSITIVE", "REJECT"})
    fn = sum(1 for r in labeled if r["human_verdict"].strip().upper() in {"FALSE_NEGATIVE", "MISSED"})

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )

    errs_ms: list[float] = []
    for r in labeled:
        hs = (r.get("human_start_ms_verified") or "").strip()
        he = (r.get("human_end_ms_verified") or "").strip()
        if hs:
            errs_ms.append(abs(float(hs) - float(r["start_sec"]) * 1000.0))
        if he:
            errs_ms.append(abs(float(he) - float(r["end_sec"]) * 1000.0))

    med_err = round(float(np.median(errs_ms)), 2) if errs_ms else "NOT_ASSESSED"
    p95_err = round(float(np.percentile(errs_ms, 95)), 2) if errs_ms else "NOT_ASSESSED"

    return {
        "status": "ASSESSED_FROM_HUMAN_REFERENCE",
        "total_csv_rows": len(rows),
        "annotated_rows": len(labeled),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "median_boundary_error_ms": med_err,
        "p95_boundary_error_ms": p95_err,
    }
