"""Controlled synthetic unit and negative tests for Phase 4 Prosody (v0.4.0)."""

from __future__ import annotations

import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml

from mehtar.prosody.evaluator import evaluate_prosody_human_csv
from mehtar.prosody.events import detect_prosody_events_and_cues
from mehtar.prosody.features import extract_clip_prosody
from mehtar.prosody.pipeline import run_phase4_prosody_pipeline
from mehtar.speech.frame_mapper import SourceFrameMap


def _load_cfg() -> dict:
    cfg_path = Path(__file__).resolve().parents[2] / "config" / "phase4_prosody.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def _make_fmap(source_id: str, duration_sec: float, fps: int = 25) -> SourceFrameMap:
    tb = Fraction(1, 12800)
    step = 12800 // fps
    n_frames = max(1, int(round(duration_sec * fps)))
    pts_ticks = [i * step for i in range(n_frames)]
    pts_sec = [Fraction(p, 1) * tb for p in pts_ticks]
    last_end = pts_ticks[-1] + step
    return SourceFrameMap(
        source_id=source_id,
        time_base=tb,
        fps_rational=Fraction(fps, 1),
        pts_ticks=pts_ticks,
        pts_seconds=pts_sec,
        duration_ticks=[step] * n_frames,
        last_end_pts=last_end,
        last_end_seconds=Fraction(last_end, 1) * tb,
    )


def test_pure_silence_has_no_f0_or_emphasis() -> None:
    cfg = _load_cfg()
    sr = 16000
    samples = np.zeros(sr * 2, dtype=np.float32)
    prosody = extract_clip_prosody(samples=samples, sr=sr, raw_vad_spans=[], cfg=cfg)
    assert prosody["baseline"]["f0_median_hz"] is None
    assert max(f["rms_dbfs"] for f in prosody["frames"]) <= -90.0
    events, cues, _ = detect_prosody_events_and_cues(
        source_id="SYN_SIL",
        prosody=prosody,
        raw_vad_info={"raw_segments": [], "raw_gaps": []},
        fmap=_make_fmap("SYN_SIL", 2.0),
        cfg=cfg,
    )
    assert [e for e in events if e["event_type"] == "acoustic_emphasis_peak"] == []
    assert cues == []


def test_known_220hz_tone_recovers_f0_accurately() -> None:
    cfg = _load_cfg()
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    samples = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    prosody = extract_clip_prosody(samples=samples, sr=sr, raw_vad_spans=[(0.0, 2.0)], cfg=cfg)
    f0_med = prosody["baseline"]["f0_median_hz"]
    assert f0_med is not None
    assert abs(f0_med - 220.0) / 220.0 <= 0.02, f"Expected ~220 Hz, got {f0_med}"
    assert prosody["baseline"]["valid_f0_ratio_in_active"] >= 0.80


def test_intensity_step_change_triggers_attack_and_emphasis_candidate() -> None:
    cfg = _load_cfg()
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float64) / sr
    env = np.where((t >= 1.2) & (t < 1.8), 0.40, 0.063)  # ~-8 dBFS vs ~-24 dBFS
    samples = (env * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    prosody = extract_clip_prosody(samples=samples, sr=sr, raw_vad_spans=[(0.0, 3.0)], cfg=cfg)
    max_slope = max(f["delta_db_per_sec"] for f in prosody["frames"])
    assert max_slope >= 40.0
    events, cues, _ = detect_prosody_events_and_cues(
        source_id="SYN_STEP",
        prosody=prosody,
        raw_vad_info={"raw_segments": [{"start_sec": 0.0, "end_sec": 3.0}], "raw_gaps": []},
        fmap=_make_fmap("SYN_STEP", 3.0),
        cfg=cfg,
    )
    emph = [e for e in events if e["event_type"] == "acoustic_emphasis_peak"]
    assert len(emph) >= 1
    assert any(1.0 <= e["start_sec"] <= 1.35 for e in emph)
    assert all(e["speaker_label"] == "UNKNOWN" for e in events)
    assert all(e["semantic_emphasis_status"] == "NOT_ASSESSED" for e in events)
    assert all(e["emotion_intent_status"] == "NOT_ASSESSED" for e in events)
    assert all(c["applied"] is False for c in cues)


def test_broadband_white_noise_quarantined_and_f0_withheld() -> None:
    cfg = _load_cfg()
    sr = 16000
    rng = np.random.default_rng(42)
    samples = (0.18 * rng.standard_normal(sr * 2)).astype(np.float32)
    prosody = extract_clip_prosody(samples=samples, sr=sr, raw_vad_spans=[(0.0, 2.0)], cfg=cfg)
    assert prosody["baseline"]["f0_median_hz"] is None
    assert prosody["baseline"]["valid_f0_ratio_in_active"] == 0.0
    events, _, _ = detect_prosody_events_and_cues(
        source_id="SYN_NOISE",
        prosody=prosody,
        raw_vad_info={"raw_segments": [{"start_sec": 0.0, "end_sec": 2.0}], "raw_gaps": []},
        fmap=_make_fmap("SYN_NOISE", 2.0),
        cfg=cfg,
    )
    assert any(e["event_type"] == "noise_or_high_floor_segment" and e["category"] == "unknown_quarantine" for e in events)
    assert [e for e in events if e["event_type"] == "acoustic_emphasis_peak"] == []


def test_overlapping_two_tones_plus_noise_does_not_claim_clean_speaker() -> None:
    cfg = _load_cfg()
    sr = 16000
    rng = np.random.default_rng(7)
    t = np.arange(sr * 2, dtype=np.float64) / sr
    samples = (
        0.16 * np.sin(2.0 * np.pi * 195.0 * t)
        + 0.16 * np.sin(2.0 * np.pi * 340.0 * t)
        + 0.09 * rng.standard_normal(t.size)
    ).astype(np.float32)
    prosody = extract_clip_prosody(samples=samples, sr=sr, raw_vad_spans=[(0.0, 2.0)], cfg=cfg)
    events, _, _ = detect_prosody_events_and_cues(
        source_id="SYN_OVL",
        prosody=prosody,
        raw_vad_info={"raw_segments": [{"start_sec": 0.0, "end_sec": 2.0}], "raw_gaps": []},
        fmap=_make_fmap("SYN_OVL", 2.0),
        cfg=cfg,
    )
    # Either F0 stays withheld/partial or quarantine fires; speaker ALWAYS remains UNKNOWN.
    assert prosody["baseline"]["valid_f0_ratio_in_active"] < 0.85 or any(
        e["category"] == "unknown_quarantine" for e in events
    )
    assert all(e["speaker_label"] == "UNKNOWN" for e in events)


def test_policy_blocks_forbidden_flags(tmp_path: Path) -> None:
    cfg = _load_cfg()
    for bad_flag in (
        "use_unverified_asr_text",
        "apply_cuts_or_effects",
        "choose_takes",
        "guess_speaker_identity",
        "allow_paid_apis",
        "allow_external_upload",
        "allow_gemini_as_reference",
    ):
        bad_cfg = {**cfg, bad_flag: True}
        cfg_file = tmp_path / f"bad_{bad_flag}.yaml"
        cfg_file.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
        dummy_manifest = tmp_path / "manifest.json"
        dummy_manifest.write_text(json.dumps({"sources": []}), encoding="utf-8")
        with pytest.raises(ValueError, match=bad_flag):
            run_phase4_prosody_pipeline(
                manifest_path=dummy_manifest,
                config_path=cfg_file,
                out_dir=tmp_path / "out",
            )


def test_evaluator_returns_not_assessed_when_blank_and_scores_synthetic(tmp_path: Path) -> None:
    blank_csv = tmp_path / "blank.csv"
    cols = ["event_id", "source_id", "category", "event_type", "start_sec", "end_sec", "human_verdict", "human_start_ms_verified", "human_end_ms_verified", "notes"]
    with blank_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerow({"event_id": "E1", "source_id": "C1517", "category": "emphasis", "event_type": "acoustic_emphasis_peak", "start_sec": "1.0", "end_sec": "1.2", "human_verdict": "", "human_start_ms_verified": "", "human_end_ms_verified": "", "notes": ""})
    res_blank = evaluate_prosody_human_csv(blank_csv)
    assert res_blank["status"] == "NOT_ASSESSED"
    assert res_blank["precision"] == "NOT_ASSESSED"
    assert res_blank["semantic_emphasis_accuracy"] == "NOT_ASSESSED"

    filled_csv = tmp_path / "filled.csv"
    with filled_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerow({"event_id": "E1", "start_sec": "1.0", "human_verdict": "TRUE_POSITIVE", "human_start_ms_verified": "1040"})
        w.writerow({"event_id": "E2", "start_sec": "2.0", "human_verdict": "TRUE_POSITIVE", "human_start_ms_verified": "2020"})
        w.writerow({"event_id": "E3", "start_sec": "3.0", "human_verdict": "FALSE_POSITIVE", "human_start_ms_verified": ""})
        w.writerow({"event_id": "E4", "start_sec": "4.0", "human_verdict": "FALSE_NEGATIVE", "human_start_ms_verified": ""})
        w.writerow({"event_id": "C1", "start_sec": "5.0", "human_verdict": "TRUE_NEGATIVE", "human_start_ms_verified": ""})
    res = evaluate_prosody_human_csv(filled_csv)
    assert res["status"] == "ASSESSED_FROM_HUMAN_REFERENCE"
    assert res["tp"] == 2 and res["fp"] == 1 and res["fn"] == 1 and res["tn"] == 1
    assert res["precision"] == round(2 / 3, 4)
    assert res["recall"] == round(2 / 3, 4)
    assert res["median_boundary_error_ms"] == 30.0
    assert res["semantic_emphasis_accuracy"] == "NOT_ASSESSED"
    assert res["emotion_intent_accuracy"] == "NOT_ASSESSED"
