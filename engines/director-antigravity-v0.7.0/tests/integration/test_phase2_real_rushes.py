import csv
import json
from pathlib import Path

from mehtar.hashing import verify_sha256
from mehtar.schema_validate import validate_document

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "workspace" / "phase2"
SCHEMAS = ROOT / "schemas"


def _load_baseline_hashes() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in (ROOT / "inputs" / "BASELINE_SHA256.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d, fp = line.split(None, 1)
            mapping[Path(fp.strip()).name] = d.strip()
    return mapping


def test_phase2_required_artifacts_exist() -> None:
    required = [
        "words.json",
        "speech_segments.json",
        "speech_events.json",
        "speaker_candidates.json",
        "transcript.raw.fa.txt",
        "transcript.display.fa.txt",
        "transcript.srt",
        "alignment_benchmark.json",
        "ground_truth_review.csv",
        "phase2_report.fa.md",
        "evidence/evidence_index.json",
    ]
    for rel in required:
        p = P2 / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty: {p}"


def test_phase2_schemas_and_policy_invariants() -> None:
    words = json.loads((P2 / "words.json").read_text(encoding="utf-8"))
    events = json.loads((P2 / "speech_events.json").read_text(encoding="utf-8"))
    speakers = json.loads((P2 / "speaker_candidates.json").read_text(encoding="utf-8"))
    bench = json.loads((P2 / "alignment_benchmark.json").read_text(encoding="utf-8"))
    ev_index = json.loads((P2 / "evidence" / "evidence_index.json").read_text(encoding="utf-8"))

    assert len(words) > 0
    for w in words:
        assert validate_document(w, SCHEMAS / "phase2_word.schema.json") == []
        assert w["fps_rational"] == "25/1"  # Never confused with 24fps ref.
        assert w["end_frame_exclusive"] > w["start_frame"]

    assert len(events) > 0
    for ev in events:
        assert validate_document(ev, SCHEMAS / "phase2_event.schema.json") == []
        assert ev["speaker_label"] == "UNKNOWN"

    assert all(s["speaker_label"] == "UNKNOWN" and s["pyannote_used"] is False for s in speakers)
    assert bench["policy"]["pyannote_used"] is False
    assert bench["policy"]["gated_models_used"] is False
    assert bench["policy"]["gemini_used_as_reference"] is False
    assert bench["human_reference_metrics"]["wer_fa"] == "NOT_ASSESSED"
    assert bench["human_reference_metrics"]["cer_fa"] == "NOT_ASSESSED"
    assert bench["human_reference_metrics"]["median_word_boundary_error_ms"] == "NOT_ASSESSED"

    # Both Small and Medium tested.
    model_ids = {r["model_id"] for r in bench["runs"]}
    assert {"small", "medium"}.issubset(model_ids)

    # All four rushes represented in words and evidence.
    assert {w["source_id"] for w in words} == {"C1517", "C1531", "C1532", "C1534"}
    assert len(ev_index) >= 4
    for item in ev_index:
        assert Path(item["audio_evidence_path"]).exists() and Path(item["audio_evidence_path"]).stat().st_size > 44
        assert Path(item["png_path"]).exists() and Path(item["png_path"]).stat().st_size > 1000


def test_phase2_ground_truth_csv_has_blank_human_columns() -> None:
    with (P2 / "ground_truth_review.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > 0
    for r in rows:
        assert r["human_text_verified"] == ""
        assert r["human_start_ms_verified"] == ""
        assert r["human_end_ms_verified"] == ""
        assert r["human_verdict"] == ""


def test_phase2_preserves_raw_source_hashes() -> None:
    manifest = json.loads((ROOT / "workspace" / "manifest.json").read_text(encoding="utf-8"))
    baseline = _load_baseline_hashes()
    for s in manifest["sources"]:
        assert verify_sha256(Path(s["path"]), baseline[s["filename"]]) is True
