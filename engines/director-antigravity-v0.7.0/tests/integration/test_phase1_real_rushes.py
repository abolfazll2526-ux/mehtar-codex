import json
from pathlib import Path

from mehtar.hashing import verify_sha256
from mehtar.schema_validate import validate_document

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "workspace"
SCHEMAS = ROOT / "schemas"


def _load_baseline_hashes() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in (ROOT / "inputs" / "BASELINE_SHA256.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, fpath = line.split(None, 1)
        mapping[Path(fpath.strip()).name] = digest.strip()
    return mapping


def test_manifest_and_benchmarks_pass_schema() -> None:
    manifest = json.loads((WORKSPACE / "manifest.json").read_text(encoding="utf-8"))
    benchmarks = json.loads((WORKSPACE / "benchmarks.json").read_text(encoding="utf-8"))
    assert validate_document(manifest, SCHEMAS / "manifest.schema.json") == []
    assert validate_document(benchmarks, SCHEMAS / "benchmarks.schema.json") == []


def test_phase0_audit_passes_schema() -> None:
    audit = json.loads((ROOT / "docs" / "phase0_audit.json").read_text(encoding="utf-8"))
    assert validate_document(audit, SCHEMAS / "phase0_audit.schema.json") == []
    assert audit["tool_count"] == 13
    by_name = {t["name"]: t for t in audit["tools"]}
    assert by_name["pyannote-audio"]["requires_model_access"] is True
    assert by_name["pyannote-audio"]["status"] == "BLOCKED_REQUIRES_USER_MODEL_CONSENT"


def test_four_real_rushes_ingested_intact_and_mapped() -> None:
    manifest = json.loads((WORKSPACE / "manifest.json").read_text(encoding="utf-8"))
    baseline = _load_baseline_hashes()

    ids = [s["source_id"] for s in manifest["sources"]]
    assert ids == ["C1517", "C1531", "C1532", "C1534"]

    for entry in manifest["sources"]:
        assert entry["source_unchanged"] is True
        assert entry["sha256"] == baseline[entry["filename"]]
        assert verify_sha256(Path(entry["path"]), baseline[entry["filename"]]) is True

        # Exact frame map exists and matches decoded frames.
        fmap = Path(entry["frame_map_path"])
        assert fmap.exists()
        line_count = sum(1 for _ in fmap.open("r", encoding="utf-8"))
        assert line_count == entry["probe"]["video"]["decoded_nb_frames"]
        assert line_count > 0

        # Proxy exists and preserves exact frame count & PTS <= 1.0 ms.
        prx = entry["proxy"]
        assert prx is not None
        assert Path(prx["path"]).exists()
        assert prx["mapping_validation"]["passed"] is True
        assert prx["mapping_validation"]["max_abs_pts_error_ms"] <= 1.0

        # Analytical mono 16kHz audio exists if source had audio.
        if entry["probe"]["audio"] is not None:
            a16 = entry["audio_16k"]
            assert a16 is not None
            assert Path(a16["path"]).exists()
            assert a16["sample_rate"] == 16000
            assert a16["channels"] == 1

        # Evidence PNGs exist and are non-empty.
        assert len(entry["evidence_images"]) == 3
        for img in entry["evidence_images"]:
            p = Path(img)
            assert p.exists() and p.stat().st_size > 1000

        # Lip-sync honesty gate.
        assert entry["av_sync"]["lip_sync_assessment"] == "NOT_ASSESSED"


def test_gemini_report_remains_deferred() -> None:
    manifest = json.loads((WORKSPACE / "manifest.json").read_text(encoding="utf-8"))
    deferred = {d["name"]: d for d in manifest["deferred_artifacts"]}
    assert "MEHTAR-SHIN-GEMINI-REANALYSIS-FA.txt" in deferred
    assert deferred["MEHTAR-SHIN-GEMINI-REANALYSIS-FA.txt"]["status"] == "DEFERRED_TO_PHASE_8"
