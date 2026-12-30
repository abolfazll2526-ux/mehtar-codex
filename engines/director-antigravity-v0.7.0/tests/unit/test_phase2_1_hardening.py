import csv
import math
import sys
import types
import wave
from pathlib import Path

import numpy as np

from mehtar.speech.evaluator import evaluate_against_human_csv
from mehtar.speech.glossary import suggest_glossary_corrections
from mehtar.speech.local_align import align_segments_locally
from mehtar.speech.persian_text import ZWNJ, normalize_persian_display


def _write_silence_wav(path: Path, seconds: float = 12.0) -> None:
    pcm = np.zeros(int(16000 * seconds), dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())


def test_regression_mi_sofreh_not_joined_while_verbs_join() -> None:
    s = normalize_persian_display("حالا میخوایم می سفره اشادی روبوتا پهنش کنیم و می گن می رم")
    assert f"می{ZWNJ}سفره" not in s
    assert "می سفره" in s
    assert f"می{ZWNJ}گن" in s
    assert f"می{ZWNJ}رم" in s
    # Also test genuine modal verb split.
    assert f"می{ZWNJ}خوام" in normalize_persian_display("من می خوام")
    assert f"نمی{ZWNJ}شه" in normalize_persian_display("این نمی شه")


def test_glossary_is_proposal_only_and_preserves_raw() -> None:
    raw = "خیلی از ماربیای زرنجا تو درکت شیم کب تابسونه پریا محمدی"
    glossary = {
        "entries": [
            {"rule_id": "G1", "canonical": "زنجان", "source_authority": "client_brief", "variants": ["زرنجا"]},
            {"rule_id": "G2", "canonical": "مربی‌های", "source_authority": "client_brief", "variants": ["ماربیای"]},
            {"rule_id": "G3", "canonical": "دایرکت شین", "source_authority": "client_brief", "variants": ["درکت شیم"]},
            {"rule_id": "G4", "canonical": "کمپ تابستونه", "source_authority": "colloquial", "variants": ["کب تابسونه"]},
            {"rule_id": "G5", "canonical": "پریا محمدی", "source_authority": "asr_observed_NEEDS_HUMAN_VERIFICATION", "variants": ["پریا محمدی"]},
        ]
    }
    suggested, proposals = suggest_glossary_corrections(
        source_id="TEST",
        text_raw=raw,
        text_display_plain=raw,
        glossary=glossary,
    )
    assert "زنجان" in suggested and "مربی‌های" in suggested and "کمپ تابستونه" in suggested
    assert "زرنجا" in raw  # Raw never mutated.
    assert all(p["status"] == "PROPOSED_PENDING_REVIEW" for p in proposals)
    assert any(p["change_type"] == "VERIFY_PROPER_NOUN" and p["raw_matched"] == "پریا محمدی" for p in proposals)


def test_local_align_rejects_multi_second_jump_on_repetition(tmp_path: Path, monkeypatch) -> None:
    wav = tmp_path / "long.wav"
    _write_silence_wav(wav, seconds=12.0)

    class _FakeWxJump:
        @staticmethod
        def align(*_args, **_kwargs):
            # Simulate a broken model attempting to pull a word 5.0 seconds back.
            return {
                "segments": [
                    {
                        "words": [
                            {"word": "زبان", "start": 0.1, "end": 0.3, "score": 0.9},
                            {"word": "خنده", "start": 0.35, "end": 0.55, "score": 0.9},
                        ]
                    }
                ]
            }

    fake_pkg = types.ModuleType("whisperx")
    fake_pkg.alignment = _FakeWxJump
    monkeypatch.setitem(sys.modules, "whisperx", fake_pkg)
    monkeypatch.setitem(sys.modules, "whisperx.alignment", _FakeWxJump)

    # Local segment starts at 8.0s; raw words at 8.1s and 8.4s -> shift inside local window is ~0.0s.
    #Wait: force a huge jump >1200ms within local window using segment [4.0, 9.0].
    asr_res = {
        "segments": [{"segment_index": 0, "start_sec": 4.0, "end_sec": 9.0, "text_raw": "زبان خنده", "compression_ratio": 1.4}],
        "words": [
            {"word_index": 0, "segment_index": 0, "text_raw": "زبان", "start_sec": 8.0, "end_sec": 8.2, "probability": 0.9, "timing_source": "fw", "alignment_status": "ESTIMATED"},
            {"word_index": 1, "segment_index": 0, "text_raw": "خنده", "start_sec": 4.15, "end_sec": 4.35, "probability": 0.9, "timing_source": "fw", "alignment_status": "ESTIMATED"},
        ],
    }
    out = align_segments_locally(asr_res, wav, align_model=object(), align_metadata={}, local_chunk_pad_ms=200.0, max_align_shift_ms=1200.0)
    assert out["rejected_jump_count"] == 1
    assert out["words"][0]["alignment_status"] == "ESTIMATED"
    assert "rejected_alignment_jump_exceeded" in out["words"][0]["alignment_issue"]
    assert out["words"][0]["start_sec"] == 8.0  # Kept raw ASR timing instead of jumped timestamp!
    assert out["words"][1]["alignment_status"] == "ALIGNED"


def test_evaluator_not_assessed_when_blank_and_accurate_when_synthetic(tmp_path: Path) -> None:
    cols = [
        "review_id", "source_id", "item_type", "start_sec", "end_sec",
        "start_frame", "end_frame_exclusive", "start_pts", "end_pts",
        "asr_text_raw", "asr_text_display", "event_type", "evidence_id",
        "human_text_verified", "human_start_ms_verified", "human_end_ms_verified",
        "human_speaker_label", "human_verdict", "notes",
    ]
    blank_csv = tmp_path / "blank.csv"
    with blank_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerow({"review_id": "R1", "source_id": "C1517", "item_type": "speech_segment", "start_sec": "1.0", "end_sec": "2.0", "asr_text_raw": "تست", "human_text_verified": ""})
    res_blank = evaluate_against_human_csv(blank_csv)
    assert res_blank["status"] == "NOT_ASSESSED"
    assert res_blank["wer_fa"] == "NOT_ASSESSED"
    assert res_blank["median_start_error_ms"] == "NOT_ASSESSED"

    # Controlled synthetic fixture solely to verify evaluator arithmetic.
    synth_csv = tmp_path / "synth_gt.csv"
    with synth_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerow({
            "review_id": "S1", "source_id": "SYNTH", "item_type": "speech_segment",
            "start_sec": "1.000", "end_sec": "2.000", "asr_text_raw": "یک دو سه چهار",
            "human_text_verified": "یک دو سه پنج", "human_start_ms_verified": "1040", "human_end_ms_verified": "2060",
        })
    res_synth = evaluate_against_human_csv(synth_csv, target_median_ms=80.0, target_p95_ms=200.0)
    assert res_synth["status"] == "ASSESSED_FROM_HUMAN_REFERENCE"
    assert res_synth["wer_fa"] == 0.25
    assert res_synth["median_start_error_ms"] == 40.0
    assert res_synth["median_end_error_ms"] == 60.0
    assert res_synth["meets_target_median_80ms"] is True
    assert res_synth["meets_target_p95_200ms"] is True
