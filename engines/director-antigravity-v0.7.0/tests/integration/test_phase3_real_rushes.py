import csv
import json
from pathlib import Path

from mehtar.hashing import verify_sha256

ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "workspace" / "phase3"


def _load_baseline_hashes() -> dict[str, str]:
    m: dict[str, str] = {}
    for line in (ROOT / "inputs" / "BASELINE_SHA256.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d, fp = line.split(None, 1)
            m[Path(fp.strip()).name] = d.strip()
    return m


def test_phase3_required_outputs_and_previous_versions_preserved() -> None:
    assert Path("/home/antigravity/mehtar-rush-engine-phase0-2_1-v0.2.1.zip").exists()
    assert (ROOT / "workspace" / "phase2_1" / "model_comparison_3way.json").exists()

    required = [
        "performance.json",
        "vision_events.json",
        "visual_quality.json",
        "uncertainty.json",
        "vision_benchmark.json",
        "vision_evaluation.json",
        "overlays_index.json",
        "vision_ground_truth_review.csv",
        "review_vision_workbench.html",
        "phase3_report.fa.md",
    ]
    for name in required:
        p = P3 / name
        assert p.exists() and p.stat().st_size > 0, f"Missing {p}"


def test_phase3_frame_counts_policy_and_proxy_caveat() -> None:
    perf = json.loads((P3 / "performance.json").read_text(encoding="utf-8"))
    qual = json.loads((P3 / "visual_quality.json").read_text(encoding="utf-8"))
    unc = json.loads((P3 / "uncertainty.json").read_text(encoding="utf-8"))
    ev = json.loads((P3 / "vision_evaluation.json").read_text(encoding="utf-8"))
    events = json.loads((P3 / "vision_events.json").read_text(encoding="utf-8"))
    overlays = json.loads((P3 / "overlays_index.json").read_text(encoding="utf-8"))

    # Strict observational policy gates.
    pol = perf["policy"]
    assert pol["observational_only"] is True
    assert pol["independent_of_speech_confirmation"] is True
    assert pol["identity_recognition_performed"] is False
    assert pol["eye_tracker_applied_to_edit"] is False
    assert pol["camera_3d_tracker_applied_to_edit"] is False
    assert pol["cuts_applied"] is False

    # Proxy caveat present.
    assert "4K" in qual["proxy_caveat"]

    # Every frame of all 4 rushes represented in landmarks JSONL matching Phase 1 manifest.
    manifest = json.loads((ROOT / "workspace" / "manifest.json").read_text(encoding="utf-8"))
    for s in manifest["sources"]:
        sid = s["source_id"]
        expected_f = s["probe"]["video"]["decoded_nb_frames"]
        assert perf["by_source"][sid]["frame_count"] == expected_f
        lm_path = Path(perf["by_source"][sid]["landmarks_jsonl"])
        assert lm_path.exists()
        count = sum(1 for _ in lm_path.open("r", encoding="utf-8"))
        assert count == expected_f

    # Normal blinks must never be flagged as edit errors.
    for e in events:
        assert e["observational_only"] is True
        if e["event_type"] == "blink_normal":
            assert e["editorial_severity"] == "NORMAL_NON_ERROR"

    # Separate condition evaluations present & NOT_ASSESSED until human review.
    for key in ("glasses_and_glare", "look_down_head_vs_gaze", "low_texture_and_camera_flow", "hand_and_body_motion"):
        assert key in unc["separate_condition_evaluation"]
        assert unc["separate_condition_evaluation"][key]["human_accuracy_status"] == "NOT_ASSESSED"

    assert ev["status"] == "NOT_ASSESSED"
    assert ev["precision"] == "NOT_ASSESSED"
    assert ev["recall"] == "NOT_ASSESSED"

    # Overlays exist and HTML is offline.
    assert len(overlays) >= 4
    for o in overlays:
        assert Path(o["png_path"]).exists()
    wb = (P3 / "review_vision_workbench.html").read_text(encoding="utf-8")
    assert "http://" not in wb and "https://" not in wb

    # Blank CSV ready for human review.
    with (P3 / "vision_ground_truth_review.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert all(r["human_verdict"] == "" for r in rows)

    # Raw SHA256 untouched.
    baseline = _load_baseline_hashes()
    for s in manifest["sources"]:
        assert verify_sha256(Path(s["path"]), baseline[s["filename"]]) is True
