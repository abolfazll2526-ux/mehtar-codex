from pathlib import Path

from mehtar.schema_validate import validate_document

SCHEMAS = Path(__file__).resolve().parents[2] / "schemas"


def test_event_cut_schema_accepts_contract_and_rejects_missing() -> None:
    valid = {
        "source_id": "C1517",
        "start_frame": 10,
        "end_frame_exclusive": 35,
        "start_pts": 5120,
        "end_pts": 17920,
        "type": "speech_pause_candidate",
        "observations": [],
        "confidence": None,
        "uncertainty": None,
        "evidence_ids": [],
        "decision": None,
        "review_status": "NOT_ASSESSED",
    }
    assert validate_document(valid, SCHEMAS / "event_cut.schema.json") == []

    invalid = dict(valid)
    del invalid["evidence_ids"]
    errors = validate_document(invalid, SCHEMAS / "event_cut.schema.json")
    assert any("evidence_ids" in e for e in errors)
