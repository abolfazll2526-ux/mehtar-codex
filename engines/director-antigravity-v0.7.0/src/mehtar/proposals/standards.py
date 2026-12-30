"""Loader and verifier for MEHTAR-Standard-Rules-v1.0.json (treated strictly as DATA)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_mehtar_standard(rules_path: Path) -> dict[str, Any]:
    """Load real Mehtar Standard V1.0 JSON and index rules by ID (never guesses rules)."""
    if not rules_path.exists():
        raise FileNotFoundError(
            f"MEHTAR-Standard-Rules-v1.0.json not found at {rules_path}. "
            "Do not guess rules; request the authorized JSON file."
        )
    doc = json.loads(rules_path.read_text(encoding="utf-8"))
    by_id: dict[str, dict[str, Any]] = {}
    for sec in doc.get("sections", []):
        for r in sec.get("rules", []):
            rid = r.get("id")
            if rid:
                by_id[rid] = {
                    "id": rid,
                    "kind": r.get("kind"),
                    "scope": r.get("scope"),
                    "title_fa": r.get("title_fa"),
                    "requirement_fa": r.get("requirement_fa"),
                    "section_number": sec.get("number"),
                    "section_title": sec.get("title"),
                }
    return {
        "release_id": doc.get("release_id"),
        "schema_version": doc.get("schema_version"),
        "owner": doc.get("owner"),
        "status": doc.get("status"),
        "rule_count": len(by_id),
        "priority_order_fa": doc.get("priority_order_fa", []),
        "beat_plan_fields": doc.get("beat_plan_fields", []),
        "rules_by_id": by_id,
    }


def resolve_rule_ids(standard: dict[str, Any], rule_ids: list[str]) -> list[dict[str, Any]]:
    """Verify every cited rule ID actually exists inside Standard V1.0."""
    by_id = standard["rules_by_id"]
    resolved: list[dict[str, Any]] = []
    for rid in rule_ids:
        if rid not in by_id:
            raise KeyError(f"Cited Mehtar rule ID does not exist in Standard V1.0: {rid}")
        r = by_id[rid]
        resolved.append({"id": r["id"], "kind": r["kind"], "title_fa": r["title_fa"]})
    return resolved
