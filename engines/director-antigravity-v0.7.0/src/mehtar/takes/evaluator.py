"""Human-reference evaluator for Phase 5 take comparison (NOT_ASSESSED when blank)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def evaluate_takes_human_csv(review_csv_path: Path) -> dict[str, Any]:
    if not review_csv_path.exists():
        raise FileNotFoundError(f"Takes review CSV not found: {review_csv_path}")

    with review_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    labeled = [r for r in rows if (r.get("human_verdict") or "").strip()]
    if not labeled:
        return {
            "status": "NOT_ASSESSED",
            "reason": "No human-verified take verdicts found in ground_truth_review.csv.",
            "total_csv_rows": len(rows),
            "annotated_rows": 0,
            "grouping_accuracy": "NOT_ASSESSED",
            "preferred_candidate_agreement": "NOT_ASSESSED",
            "semantic_delivery_validation": "NOT_ASSESSED",
            "calibration_status": "UNCALIBRATED_INITIAL_HEURISTIC",
            "note": "Synthetic unit tests verify code logic ONLY and are never counted as human validation.",
        }

    agreed = sum(
        1 for r in labeled
        if r["human_verdict"].strip().upper() in {"AGREE", "APPROVE", "PREFERRED_CONFIRMED", "CONFIRMED"}
    )
    disagreed = sum(
        1 for r in labeled
        if r["human_verdict"].strip().upper() in {"DISAGREE", "REJECT", "SWAP_PREFERRED"}
    )
    uncertain = len(labeled) - agreed - disagreed

    return {
        "status": "ASSESSED_FROM_HUMAN_REFERENCE",
        "total_csv_rows": len(rows),
        "annotated_rows": len(labeled),
        "agreed_with_suggestion": agreed,
        "disagreed_with_suggestion": disagreed,
        "uncertain_or_other": uncertain,
        "preferred_candidate_agreement": round(agreed / (agreed + disagreed), 4) if (agreed + disagreed) > 0 else None,
        "semantic_delivery_validation": "HUMAN_REVIEW_REQUIRED_PER_GROUP",
        "calibration_status": "UNCALIBRATED_INITIAL_HEURISTIC",
        "note": "Synthetic unit tests verify code logic ONLY and are never counted as human validation.",
    }
