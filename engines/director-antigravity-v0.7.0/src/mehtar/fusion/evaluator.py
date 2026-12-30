"""Human-reference evaluator for Phase 6 multimodal fusion (NOT_ASSESSED when blank)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def evaluate_fusion_human_csv(review_csv_path: Path) -> dict[str, Any]:
    if not review_csv_path.exists():
        raise FileNotFoundError(f"Fusion review CSV not found: {review_csv_path}")

    with review_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    labeled = [r for r in rows if (r.get("human_verdict") or "").strip()]
    if not labeled:
        return {
            "status": "NOT_ASSESSED",
            "reason": "No human-verified fusion verdicts found in ground_truth_review.csv.",
            "total_csv_rows": len(rows),
            "annotated_rows": 0,
            "semantic_beat_accuracy": "NOT_ASSESSED",
            "conflict_resolution_status": "NOT_ASSESSED",
            "editorial_moment_precision": "NOT_ASSESSED",
            "lip_sync_feasibility": "NOT_ASSESSED",
            "final_take_selection_accuracy": "NOT_ASSESSED",
            "note": "Synthetic unit tests verify code logic ONLY and are never counted as human validation.",
        }

    confirmed = sum(1 for r in labeled if r["human_verdict"].strip().upper() in {"CONFIRM", "AGREE", "APPROVE"})
    rejected = sum(1 for r in labeled if r["human_verdict"].strip().upper() in {"REJECT", "DISAGREE", "REVISE"})
    return {
        "status": "ASSESSED_FROM_HUMAN_REFERENCE",
        "total_csv_rows": len(rows),
        "annotated_rows": len(labeled),
        "confirmed": confirmed,
        "rejected_or_revised": rejected,
        "semantic_beat_accuracy": round(confirmed / (confirmed + rejected), 4) if (confirmed + rejected) > 0 else None,
        "conflict_resolution_status": "HUMAN_REVIEW_IN_PROGRESS",
        "lip_sync_feasibility": "NOT_ASSESSED",
        "note": "Synthetic unit tests verify code logic ONLY and are never counted as human validation.",
    }
