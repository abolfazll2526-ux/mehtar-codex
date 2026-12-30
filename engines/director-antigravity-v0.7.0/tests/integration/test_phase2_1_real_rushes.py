import csv
import json
from pathlib import Path

from mehtar.hashing import verify_sha256
from mehtar.speech.persian_text import ZWNJ

ROOT = Path(__file__).resolve().parents[2]
P21 = ROOT / "workspace" / "phase2_1"
P20 = ROOT / "workspace" / "phase2"


def _load_baseline_hashes() -> dict[str, str]:
    m: dict[str, str] = {}
    for line in (ROOT / "inputs" / "BASELINE_SHA256.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d, fp = line.split(None, 1)
            m[Path(fp.strip()).name] = d.strip()
    return m


def test_v020_outputs_preserved_and_v021_artifacts_exist() -> None:
    assert (P20 / "alignment_benchmark.json").exists()
    assert (Path("/home/antigravity/mehtar-rush-engine-phase0-2-v0.2.0.zip")).exists()

    required = [
        "model_comparison_3way.json",
        "disagreements.json",
        "segments_hardened.json",
        "words_local_aligned.json",
        "glossary_corrections_log.json",
        "suspicious_tokens.json",
        "countdown_audits.json",
        "human_evaluation.json",
        "raw_3way_transcripts.json",
        "ground_truth_review.csv",
        "review_workbench.html",
        "phase2_1_report.fa.md",
    ]
    for name in required:
        p = P21 / name
        assert p.exists() and p.stat().st_size > 0, f"Missing {p}"


def test_phase2_1_invariants_honesty_and_regression() -> None:
    comp = json.loads((P21 / "model_comparison_3way.json").read_text(encoding="utf-8"))
    assert comp["policy"]["pyannote_used"] is False
    assert comp["policy"]["gated_models_used"] is False
    assert comp["policy"]["gemini_used_as_reference"] is False
    assert comp["policy"]["paid_apis_used"] is False
    assert comp["human_reference_evaluation"]["status"] == "NOT_ASSESSED"
    assert comp["human_reference_evaluation"]["wer_fa"] == "NOT_ASSESSED"

    # Regression check: no 'می‌سفره' anywhere in hardened segments.
    segs = json.loads((P21 / "segments_hardened.json").read_text(encoding="utf-8"))
    for s in segs:
        assert f"می{ZWNJ}سفره" not in s["text_display"]
        assert f"می{ZWNJ}سفره" not in s["text_display_suggested"]

    # Glossary suggestions must all be PROPOSED_PENDING_REVIEW and non-destructive.
    glog = json.loads((P21 / "glossary_corrections_log.json").read_text(encoding="utf-8"))
    assert len(glog) > 0
    assert all(g["status"] == "PROPOSED_PENDING_REVIEW" for g in glog)

    # Countdown audits must have >= 1.0s margin (clamped cleanly at clip start 0.0) and UNKNOWN speaker.
    cds = json.loads((P21 / "countdown_audits.json").read_text(encoding="utf-8"))
    cd_ids = {c["source_id"] for c in cds}
    assert {"C1532", "C1534"}.issubset(cd_ids)
    for c in cds:
        assert c["speaker_label"] == "UNKNOWN"
        assert Path(c["evidence_audio_path"]).exists()
        assert c["snippet_end_sec"] - c["target_end_sec"] >= 0.95
        if c["target_start_sec"] >= 1.0:
            assert c["target_start_sec"] - c["snippet_start_sec"] >= 0.95
        else:
            assert c["snippet_start_sec"] == 0.0

    # Suspicious trailing token ('شاید' in C1534) flagged, NOT deleted.
    susp = json.loads((P21 / "suspicious_tokens.json").read_text(encoding="utf-8"))
    assert any(t["source_id"] == "C1534" and "شاید" in t["text_raw"] for t in susp)
    assert all(t["decision"] == "KEEP_FLAGGED_DO_NOT_DELETE" for t in susp)

    # Local alignment must prevent multi-second jumps (> 1200ms).
    words = json.loads((P21 / "words_local_aligned.json").read_text(encoding="utf-8"))
    for w in words:
        if w["alignment_status"] == "ALIGNED" and w.get("start_delta_vs_asr_ms") is not None:
            assert abs(float(w["start_delta_vs_asr_ms"])) <= 1200.0

    # Disagreements carry audio snippets and stay PENDING_REVIEW.
    diffs = json.loads((P21 / "disagreements.json").read_text(encoding="utf-8"))
    assert len(diffs) > 0
    for d in diffs:
        assert Path(d["evidence_audio_path"]).exists()
        assert d["review_status"] == "PENDING_REVIEW"

    # Workbench HTML is offline (no http/https CDN script/link tags).
    wb = (P21 / "review_workbench.html").read_text(encoding="utf-8")
    assert "http://" not in wb and "https://" not in wb
    assert "ground_truth_review.csv" in wb

    # Ground-truth CSV starts blank for human verification.
    with (P21 / "ground_truth_review.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > 0 and all(r["human_text_verified"] == "" for r in rows)

    # Raw input SHA256 untouched.
    manifest = json.loads((ROOT / "workspace" / "manifest.json").read_text(encoding="utf-8"))
    baseline = _load_baseline_hashes()
    for s in manifest["sources"]:
        assert verify_sha256(Path(s["path"]), baseline[s["filename"]]) is True
