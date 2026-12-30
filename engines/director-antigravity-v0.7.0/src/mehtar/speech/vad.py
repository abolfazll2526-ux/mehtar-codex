"""Silero VAD (ONNX CPU) with margin ablation, pause profiling, and syllable-clipping checks."""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

import numpy as np


def load_pcm16_mono(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load 16kHz mono PCM16 WAV as float32 array in [-1.0, 1.0]."""
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if ch != 1 or sw != 2:
        raise ValueError(f"Expected mono 16-bit PCM WAV, got ch={ch}, sampwidth={sw}")
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sr


def rms_dbfs(samples: np.ndarray) -> float:
    """Compute RMS level in dBFS (clamped at -96 dBFS for exact silence)."""
    if samples.size == 0:
        return -96.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms <= 1e-5:
        return -96.0
    return round(20.0 * math.log10(rms), 2)


def acoustic_band_features(samples: np.ndarray, sr: int) -> dict[str, float]:
    """Compute lightweight NumPy acoustic features for candidate event/speaker profiling."""
    if samples.size == 0:
        return {"rms_dbfs": -96.0, "peak_dbfs": -96.0, "zcr": 0.0, "spectral_centroid_hz": 0.0, "high_band_ratio": 0.0}
    rms = rms_dbfs(samples)
    peak = float(np.max(np.abs(samples)))
    peak_dbfs = round(20.0 * math.log10(peak), 2) if peak > 1e-5 else -96.0
    signs = np.signbit(samples)
    zcr = float(np.mean(signs[1:] != signs[:-1])) if samples.size > 1 else 0.0

    # Windowed FFT magnitude spectrum for centroid and broadband breath ratio.
    window = np.hanning(samples.size)
    spec = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(samples.size, d=1.0 / sr)
    mag_sum = float(np.sum(spec))
    if mag_sum <= 1e-9:
        centroid = 0.0
        high_ratio = 0.0
    else:
        centroid = float(np.sum(freqs * spec) / mag_sum)
        energy = spec ** 2
        total_e = float(np.sum(energy))
        high_e = float(np.sum(energy[freqs >= 2000.0]))
        high_ratio = high_e / total_e if total_e > 1e-12 else 0.0

    return {
        "rms_dbfs": rms,
        "peak_dbfs": peak_dbfs,
        "zcr": round(zcr, 5),
        "spectral_centroid_hz": round(centroid, 1),
        "high_band_ratio": round(high_ratio, 4),
    }


def merge_and_pad_segments(
    raw_segments: list[tuple[float, float]],
    total_duration_sec: float,
    pad_ms: float = 250.0,
    merge_gap_ms: float = 180.0,
) -> list[tuple[float, float]]:
    """Pad raw VAD spans symmetrically and merge overlapping/close segments."""
    if not raw_segments:
        return []
    pad = max(0.0, pad_ms / 1000.0)
    merge_gap = max(0.0, merge_gap_ms / 1000.0)
    padded = sorted(
        (max(0.0, s - pad), min(total_duration_sec, e + pad))
        for s, e in raw_segments
        if e > s
    )
    merged: list[list[float]] = [[padded[0][0], padded[0][1]]]
    for s, e in padded[1:]:
        if s - merged[-1][1] <= merge_gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(round(s, 6), round(e, 6)) for s, e in merged]


def measure_boundary_leakage(
    samples: np.ndarray,
    sr: int,
    segments: list[tuple[float, float]],
    noise_floor_dbfs: float,
    probe_ms: float = 80.0,
) -> dict[str, Any]:
    """Measure audio energy right outside each VAD boundary to flag potential syllable clipping.

    If the 80ms strip immediately before `start` or after `end` exceeds the clip's
    noise floor by >= 6 dB, the margin may be clipping soft syllable attacks or releases.
    """
    probe_n = max(1, int(round(sr * probe_ms / 1000.0)))
    clip_warnings = 0
    edge_deltas_db: list[float] = []
    for s, e in segments:
        s_idx = int(round(s * sr))
        e_idx = int(round(e * sr))
        if s_idx > probe_n:
            pre_db = rms_dbfs(samples[s_idx - probe_n : s_idx])
            delta = pre_db - noise_floor_dbfs
            edge_deltas_db.append(delta)
            if delta >= 6.0:
                clip_warnings += 1
        if e_idx + probe_n <= samples.size:
            post_db = rms_dbfs(samples[e_idx : e_idx + probe_n])
            delta = post_db - noise_floor_dbfs
            edge_deltas_db.append(delta)
            if delta >= 6.0:
                clip_warnings += 1
    return {
        "noise_floor_dbfs": noise_floor_dbfs,
        "edges_checked": len(edge_deltas_db),
        "potential_clipped_edges": clip_warnings,
        "max_edge_above_floor_db": round(max(edge_deltas_db), 2) if edge_deltas_db else None,
        "mean_edge_above_floor_db": round(float(np.mean(edge_deltas_db)), 2) if edge_deltas_db else None,
    }


def estimate_noise_floor_dbfs(samples: np.ndarray, sr: int, frame_ms: float = 30.0) -> float:
    """Estimate background noise floor as the 15th percentile frame RMS dBFS."""
    n = max(1, int(round(sr * frame_ms / 1000.0)))
    if samples.size < n:
        return rms_dbfs(samples)
    levels: list[float] = []
    for i in range(0, samples.size - n + 1, n):
        levels.append(rms_dbfs(samples[i : i + n]))
    return round(float(np.percentile(levels, 15)), 2) if levels else -96.0


def run_silero_vad_onnx(
    wav_path: Path,
    threshold: float = 0.45,
    min_speech_duration_ms: int = 120,
    min_silence_duration_ms: int = 150,
    margin_ablation_ms: tuple[int, ...] = (0, 120, 250, 350),
    default_margin_ms: int = 250,
    merge_gap_ms: int = 180,
) -> dict[str, Any]:
    """Run Silero VAD in strict ONNX CPU mode and compute margin ablation metrics."""
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    samples, sr = load_pcm16_mono(wav_path)
    if sr != 16000:
        raise ValueError(f"Silero VAD expects 16kHz audio, got {sr}Hz")
    total_dur = samples.size / sr

    model = load_silero_vad(onnx=True)
    wav_tensor = torch.from_numpy(samples)
    raw_ts = get_speech_timestamps(
        wav_tensor,
        model,
        sampling_rate=sr,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=0,
        return_seconds=True,
    )
    raw_spans = [(float(seg["start"]), float(seg["end"])) for seg in raw_ts]
    noise_floor = estimate_noise_floor_dbfs(samples, sr)

    ablation: list[dict[str, Any]] = []
    for pad in margin_ablation_ms:
        adj = merge_and_pad_segments(raw_spans, total_dur, pad_ms=pad, merge_gap_ms=merge_gap_ms)
        leak = measure_boundary_leakage(samples, sr, adj, noise_floor_dbfs=noise_floor)
        total_speech_sec = round(sum(e - s for s, e in adj), 4)
        ablation.append(
            {
                "pad_ms": pad,
                "segment_count": len(adj),
                "speech_coverage_sec": total_speech_sec,
                "speech_coverage_ratio": round(total_speech_sec / total_dur, 4) if total_dur > 0 else 0.0,
                **leak,
            }
        )

    default_spans = merge_and_pad_segments(
        raw_spans, total_dur, pad_ms=default_margin_ms, merge_gap_ms=merge_gap_ms
    )

    # Identify silence/pause gaps between RAW unpadded speech spans so pauses aren't erased.
    gaps: list[dict[str, Any]] = []
    cursor = 0.0
    for s, e in raw_spans:
        if s - cursor >= 0.15:
            g_samp = samples[int(round(cursor * sr)) : int(round(s * sr))]
            gaps.append(
                {
                    "start_sec": round(cursor, 4),
                    "end_sec": round(s, 4),
                    "duration_ms": round((s - cursor) * 1000.0, 1),
                    "position": "leading" if cursor == 0.0 else "inter_speech",
                    **acoustic_band_features(g_samp, sr),
                }
            )
        cursor = max(cursor, e)
    if total_dur - cursor >= 0.15:
        g_samp = samples[int(round(cursor * sr)) :]
        gaps.append(
            {
                "start_sec": round(cursor, 4),
                "end_sec": round(total_dur, 4),
                "duration_ms": round((total_dur - cursor) * 1000.0, 1),
                "position": "trailing",
                **acoustic_band_features(g_samp, sr),
            }
        )

    return {
        "backend": "silero-vad-onnx-cpu",
        "sample_rate": sr,
        "duration_sec": round(total_dur, 6),
        "threshold": threshold,
        "noise_floor_dbfs": noise_floor,
        "raw_segments": [{"start_sec": round(s, 4), "end_sec": round(e, 4)} for s, e in raw_spans],
        "padded_segments": [{"start_sec": round(s, 4), "end_sec": round(e, 4)} for s, e in default_spans],
        "default_margin_ms": default_margin_ms,
        "merge_gap_ms": merge_gap_ms,
        "margin_ablation": ablation,
        "raw_gaps": gaps,
    }
