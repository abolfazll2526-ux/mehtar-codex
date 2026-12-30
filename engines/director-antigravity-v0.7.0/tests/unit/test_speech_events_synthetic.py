import json
import wave
from pathlib import Path

import numpy as np

from mehtar.speech.events import detect_speech_events
from mehtar.speech.frame_mapper import load_source_frame_map
from mehtar.speech.vad import merge_and_pad_segments, measure_boundary_leakage


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_synthetic_speech_events_pause_repetition_countdown_unknown_speaker(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 4.0, 4 * sr, endpoint=False)
    sig = np.zeros_like(t, dtype=np.float32)
    # Burst 1 (0.5..1.5s) and Burst 2 (2.2..3.5s) with elevated noise in gap (1.5..2.2s).
    sig[(t >= 0.5) & (t < 1.5)] = 0.2 * np.sin(2 * np.pi * 220 * t[(t >= 0.5) & (t < 1.5)])
    sig[(t >= 2.2) & (t < 3.5)] = 0.2 * np.sin(2 * np.pi * 300 * t[(t >= 2.2) & (t < 3.5)])
    rng = np.random.default_rng(42)
    sig[(t >= 1.6) & (t < 2.0)] = 0.03 * rng.standard_normal(int(0.4 * sr)).astype(np.float32)
    wav_path = tmp_path / "synth.wav"
    _write_wav(wav_path, sig, sr)

    fm_path = tmp_path / "fm.jsonl"
    rows = [
        {"frame_index": i, "pts": i * 512, "duration_ticks": 512, "time_base": "1/12800", "pts_time_sec": f"{i}/25"}
        for i in range(100)
    ]
    fm_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    fmap = load_source_frame_map("SYNTH", fm_path, "25/1")

    vad_info = {
        "noise_floor_dbfs": -60.0,
        "raw_segments": [{"start_sec": 0.5, "end_sec": 1.5}, {"start_sec": 2.2, "end_sec": 3.5}],
        "raw_gaps": [
            {"start_sec": 1.5, "end_sec": 2.2, "duration_ms": 700.0, "position": "inter_speech", "rms_dbfs": -32.0, "high_band_ratio": 0.5},
        ],
    }
    words = [
        {"text_raw": "سه", "text_display": "سه", "start_sec": 0.5, "end_sec": 0.7, "probability": 0.9, "alignment_status": "ALIGNED", "source_origin": "test"},
        {"text_raw": "3", "text_display": "۳", "start_sec": 2.0, "end_sec": 2.1, "probability": 0.9, "alignment_status": "ALIGNED", "source_origin": "test"},
        {"text_raw": "2", "text_display": "۲", "start_sec": 2.1, "end_sec": 2.2, "probability": 0.9, "alignment_status": "ALIGNED", "source_origin": "test"},
        {"text_raw": "خیلی", "text_display": "خیلی", "start_sec": 2.2, "end_sec": 2.4, "probability": 0.9, "alignment_status": "ALIGNED", "source_origin": "test"},
        {"text_raw": "خیلی", "text_display": "خیلی", "start_sec": 2.4, "end_sec": 2.6, "probability": 0.4, "alignment_status": "ESTIMATED", "alignment_issue": "test", "source_origin": "test"},
    ]
    events, speakers = detect_speech_events(
        source_id="SYNTH",
        wav_path=wav_path,
        fmap=fmap,
        vad_info=vad_info,
        words=words,
        cfg_events={"pause_short_min_ms": 150, "pause_medium_min_ms": 450, "pause_long_min_ms": 900, "low_confidence_threshold": 0.65},
    )
    types = {e["event_type"] for e in events}
    assert "pause_medium" in types
    assert "possible_breath_candidate" in types or "possible_offcamera_voice_candidate" in types
    assert "countdown_or_crew_cue_candidate" in types
    assert "repetition_or_stutter_candidate" in types
    assert "low_confidence_or_uncertain_word" in types
    assert "unaligned_word_timing" in types
    assert all(s["speaker_label"] == "UNKNOWN" and s["pyannote_used"] is False for s in speakers)


def test_vad_padding_prevents_syllable_edge_clipping() -> None:
    sr = 16000
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False)
    sig = np.zeros_like(t, dtype=np.float32)
    # Soft attack starts at 0.85s, core loud at 1.00..1.40s, soft release until 1.55s.
    sig[(t >= 0.85) & (t < 1.55)] = 0.05 * np.sin(2 * np.pi * 250 * t[(t >= 0.85) & (t < 1.55)])
    sig[(t >= 1.00) & (t < 1.40)] = 0.25 * np.sin(2 * np.pi * 250 * t[(t >= 1.00) & (t < 1.40)])

    tight = merge_and_pad_segments([(1.00, 1.40)], 2.0, pad_ms=0.0)
    padded = merge_and_pad_segments([(1.00, 1.40)], 2.0, pad_ms=250.0)

    leak_tight = measure_boundary_leakage(sig, sr, tight, noise_floor_dbfs=-60.0)
    leak_padded = measure_boundary_leakage(sig, sr, padded, noise_floor_dbfs=-60.0)
    assert leak_tight["potential_clipped_edges"] == 2
    assert leak_padded["potential_clipped_edges"] == 0
