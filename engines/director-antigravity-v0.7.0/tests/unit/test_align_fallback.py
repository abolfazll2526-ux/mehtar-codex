import math
import wave
from pathlib import Path

import numpy as np

from mehtar.speech import align as align_mod


def _write_dummy_wav(path: Path) -> None:
    pcm = np.zeros(16000 * 2, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())


def test_align_preserves_skipped_and_missing_words(tmp_path: Path, monkeypatch) -> None:
    wav = tmp_path / "dummy.wav"
    _write_dummy_wav(wav)

    class _FakeWx:
        @staticmethod
        def align(*_args, **_kwargs):
            # Returns first word aligned, skips second ("۱۲"), returns NaN on third.
            return {
                "segments": [
                    {
                        "words": [
                            {"word": "خیلی", "start": 0.12, "end": 0.45, "score": 0.91},
                            {"word": "سال", "start": math.nan, "end": 1.2, "score": 0.1},
                        ]
                    }
                ]
            }

    import sys
    import types

    fake_pkg = types.ModuleType("whisperx")
    fake_pkg.alignment = _FakeWx
    monkeypatch.setitem(sys.modules, "whisperx", fake_pkg)
    monkeypatch.setitem(sys.modules, "whisperx.alignment", _FakeWx)

    asr_res = {
        "segments": [{"start_sec": 0.0, "end_sec": 1.5, "text_raw": "خیلی ۱۲ سال"}],
        "words": [
            {"word_index": 0, "segment_index": 0, "text_raw": "خیلی", "start_sec": 0.10, "end_sec": 0.40, "probability": 0.9, "timing_source": "fw", "alignment_status": "ESTIMATED"},
            {"word_index": 1, "segment_index": 0, "text_raw": "۱۲", "start_sec": 0.50, "end_sec": 0.80, "probability": 0.8, "timing_source": "fw", "alignment_status": "ESTIMATED"},
            {"word_index": 2, "segment_index": 0, "text_raw": "سال", "start_sec": None, "end_sec": None, "probability": 0.5, "timing_source": "fw", "alignment_status": "ESTIMATED"},
        ],
    }

    out = align_mod.align_segments_persian(asr_res, wav, align_model=object(), align_metadata={}, device="cpu")
    assert len(out["words"]) == 3
    assert out["aligned_word_count"] == 1
    assert out["estimated_word_count"] == 1
    assert out["not_assessed_word_count"] == 1
    assert out["words"][0]["alignment_status"] == "ALIGNED"
    assert out["words"][0]["start_delta_vs_asr_ms"] == 20.0
    assert out["words"][1]["alignment_status"] == "ESTIMATED"
    assert out["words"][2]["alignment_status"] == "NOT_ASSESSED"
