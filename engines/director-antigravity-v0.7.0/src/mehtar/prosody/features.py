"""CPU acoustic prosody feature extraction (RMS, F0, onset, flatness, speech rate proxy).

Strict invariants:
- Purely acoustic (reads 16kHz mono PCM WAV + optional raw acoustic VAD spans).
- Unreliable F0 (unvoiced, low prob, noisy flatness, octave jump) is marked `UNKNOWN` (None).
- All normalizations are relative to that SAME clip's voiced speech baseline.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.signal import savgol_filter


def load_wav_mono_float(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load mono PCM16 WAV as float32 in [-1.0, 1.0]."""
    if not wav_path.exists():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if ch != 1 or sw != 2:
        raise ValueError(f"Expected mono 16-bit PCM WAV, got ch={ch}, sampwidth={sw}")
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, sr


def _in_any_span(t: float, spans: list[tuple[float, float]]) -> bool:
    for s, e in spans:
        if s <= t <= e:
            return True
    return False


def _rms_to_dbfs(rms: np.ndarray) -> np.ndarray:
    safe = np.maximum(rms.astype(np.float64), 1e-5)
    return np.clip(20.0 * np.log10(safe), -96.0, 0.0)


def extract_clip_prosody(
    samples: np.ndarray,
    sr: int,
    raw_vad_spans: list[tuple[float, float]] | None,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Extract frame-level (10ms hop) and clip-level normalized acoustic prosody."""
    audio_cfg = cfg["audio"]
    f0_cfg = cfg["f0"]
    frame_length = int(audio_cfg.get("frame_length", 1024))
    hop_length = int(audio_cfg.get("hop_length", 160))
    hop_sec = hop_length / float(sr)
    duration_sec = samples.size / float(sr)

    if samples.size < frame_length:
        # Pad tiny synthetic clips cleanly so librosa never crashes.
        padded = np.pad(samples, (0, frame_length - samples.size))
    else:
        padded = samples

    rms = librosa.feature.rms(y=padded, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    rms_db = _rms_to_dbfs(rms)
    flatness = librosa.feature.spectral_flatness(y=padded, n_fft=frame_length, hop_length=hop_length, center=True)[0]
    centroid = librosa.feature.spectral_centroid(y=padded, sr=sr, n_fft=frame_length, hop_length=hop_length, center=True)[0]
    zcr = librosa.feature.zero_crossing_rate(y=padded, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    onset_env = librosa.onset.onset_strength(y=padded, sr=sr, hop_length=hop_length, n_fft=frame_length, center=True)

    # Align array lengths cleanly to minimum common frame count.
    n_frames = min(len(rms), len(rms_db), len(flatness), len(centroid), len(zcr), len(onset_env))
    rms = rms[:n_frames]
    rms_db = rms_db[:n_frames]
    flatness = flatness[:n_frames]
    centroid = centroid[:n_frames]
    zcr = zcr[:n_frames]
    onset_env = onset_env[:n_frames]
    times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop_length)
    times = np.clip(times, 0.0, duration_sec)

    # Determine active spans strictly acoustically (Silero raw spans if provided; else energy mask).
    noise_floor_db = float(np.percentile(rms_db, 15)) if n_frames else -96.0
    if raw_vad_spans is not None:
        in_vad = np.array([_in_any_span(float(t), raw_vad_spans) for t in times], dtype=bool)
    else:
        active_thr = max(noise_floor_db + 8.0, -50.0)
        in_vad = rms_db >= active_thr

    # Guard pure silence or near-silent clips before running expensive pyin.
    max_db = float(np.max(rms_db)) if n_frames else -96.0
    if max_db <= -65.0 or not np.any(in_vad):
        f0_raw = np.full(n_frames, np.nan)
        voiced_flag = np.zeros(n_frames, dtype=bool)
        voiced_prob = np.zeros(n_frames, dtype=np.float64)
    else:
        f0_raw, voiced_flag, voiced_prob = librosa.pyin(
            padded,
            fmin=float(f0_cfg.get("fmin_hz", 65.0)),
            fmax=float(f0_cfg.get("fmax_hz", 450.0)),
            sr=sr,
            frame_length=frame_length,
            hop_length=hop_length,
            center=True,
        )
        f0_raw = f0_raw[:n_frames]
        voiced_flag = np.asarray(voiced_flag[:n_frames], dtype=bool)
        voiced_prob = np.nan_to_num(voiced_prob[:n_frames], nan=0.0)

    min_vprob = float(f0_cfg.get("min_voiced_prob", 0.60))
    max_flat_f0 = float(f0_cfg.get("max_spectral_flatness_for_valid_f0", 0.35))
    max_jump_st = float(f0_cfg.get("max_jump_semitones_per_hop", 9.0))

    f0_valid_mask = (
        voiced_flag
        & np.isfinite(f0_raw)
        & (voiced_prob >= min_vprob)
        & (flatness <= max_flat_f0)
        & (rms_db > -60.0)
    )

    # Mark sudden octave jumps (>9 semitones in 10ms) as invalid/UNKNOWN.
    jump_invalid = np.zeros(n_frames, dtype=bool)
    prev_valid_hz: float | None = None
    prev_valid_i = -999
    for i in range(n_frames):
        if f0_valid_mask[i]:
            hz = float(f0_raw[i])
            if prev_valid_hz is not None and (i - prev_valid_i) <= 3:
                st_diff = abs(12.0 * math.log2(hz / prev_valid_hz))
                if st_diff > max_jump_st:
                    jump_invalid[i] = True
                    f0_valid_mask[i] = False
                    continue
            prev_valid_hz = hz
            prev_valid_i = i

    f0_clean = np.where(f0_valid_mask, f0_raw, np.nan)

    # Per-clip voiced speech normalization (never cross-clip global loudness!).
    speech_rms = rms_db[in_vad] if np.any(in_vad) else rms_db
    voiced_rms_med = float(np.median(speech_rms)) if speech_rms.size else -96.0
    voiced_rms_std = float(np.std(speech_rms)) if speech_rms.size else 1.0
    if voiced_rms_std < 1e-3:
        voiced_rms_std = 1.0
    rms_rel_db = rms_db - voiced_rms_med
    rms_z = (rms_db - voiced_rms_med) / voiced_rms_std

    # Intensity slope (dB/s) smoothed lightly with Savitzky-Golay when long enough.
    if n_frames >= 7:
        rms_smooth = savgol_filter(rms_db, window_length=7, polyorder=2)
    else:
        rms_smooth = rms_db
    delta_db_per_sec = np.gradient(rms_smooth, hop_sec) if n_frames >= 2 else np.zeros(n_frames)

    valid_f0_vals = f0_clean[np.isfinite(f0_clean)]
    if valid_f0_vals.size >= 5:
        f0_med_hz = float(np.median(valid_f0_vals))
        f0_iqr_hz = float(np.percentile(valid_f0_vals, 75) - np.percentile(valid_f0_vals, 25))
        f0_st = np.where(np.isfinite(f0_clean), 12.0 * np.log2(np.maximum(f0_clean, 1e-6) / f0_med_hz), np.nan)
    else:
        f0_med_hz = None
        f0_iqr_hz = None
        f0_st = np.full(n_frames, np.nan)

    # Acoustic syllable-like onsets strictly inside active speech spans and above silence.
    onset_times: list[float] = []
    onset_strengths: list[float] = []
    if max_db > -55.0 and np.any(in_vad) and float(np.max(onset_env)) > 0.25:
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop_length,
            backtrack=False,
            delta=0.12,
            wait=max(1, int(round(0.08 / hop_sec))),
        )
        for of in onset_frames:
            idx = int(of)
            if 0 <= idx < n_frames and in_vad[idx] and rms_db[idx] > max(noise_floor_db + 5.0, -52.0):
                onset_times.append(round(float(times[idx]), 4))
                onset_strengths.append(round(float(onset_env[idx]), 4))

    # Local speech rate proxy (onsets per voiced second).
    ev_cfg = cfg["events"]
    win_sec = float(ev_cfg.get("rate_window_sec", 1.6))
    step_sec = float(ev_cfg.get("rate_step_sec", 0.4))
    rate_curve: list[dict[str, Any]] = []
    onset_arr = np.array(onset_times, dtype=np.float64)
    cursor = 0.0
    while cursor + 0.5 <= duration_sec:
        w_end = min(duration_sec, cursor + win_sec)
        mask_w = (times >= cursor) & (times <= w_end) & in_vad
        voiced_sec = float(np.count_nonzero(mask_w)) * hop_sec
        if voiced_sec >= 0.45:
            n_on = int(np.count_nonzero((onset_arr >= cursor) & (onset_arr < w_end)))
            rate_curve.append(
                {
                    "start_sec": round(cursor, 3),
                    "end_sec": round(w_end, 3),
                    "voiced_sec": round(voiced_sec, 3),
                    "onset_count": n_on,
                    "onsets_per_voiced_sec": round(n_on / voiced_sec, 3),
                }
            )
        cursor += step_sec

    rates = [r["onsets_per_voiced_sec"] for r in rate_curve]
    med_rate = round(float(np.median(rates)), 3) if rates else None
    iqr_rate = round(float(np.percentile(rates, 75) - np.percentile(rates, 25)), 3) if len(rates) >= 4 else None

    # Build compact frame records (every 10ms).
    frames: list[dict[str, Any]] = []
    for i in range(n_frames):
        f0_hz = round(float(f0_clean[i]), 2) if np.isfinite(f0_clean[i]) else None
        st_val = round(float(f0_st[i]), 3) if np.isfinite(f0_st[i]) else None
        if f0_hz is not None:
            f0_stat = "VALID_VOICED"
        elif jump_invalid[i]:
            f0_stat = "UNKNOWN_OCTAVE_JUMP"
        elif in_vad[i] and rms_db[i] > -48.0 and flatness[i] > max_flat_f0:
            f0_stat = "UNKNOWN_NOISY_OR_UNVOICED_CONSONANT"
        elif in_vad[i] and rms_db[i] > -48.0 and voiced_prob[i] > 0.0:
            f0_stat = "UNKNOWN_LOW_VOICED_PROB"
        else:
            f0_stat = "UNVOICED_OR_SILENCE"

        frames.append(
            {
                "t": round(float(times[i]), 4),
                "in_vad": bool(in_vad[i]),
                "rms_dbfs": round(float(rms_db[i]), 2),
                "rms_rel_voiced_db": round(float(rms_rel_db[i]), 2),
                "rms_z": round(float(rms_z[i]), 3),
                "delta_db_per_sec": round(float(delta_db_per_sec[i]), 2),
                "f0_hz": f0_hz,
                "f0_st_rel_med": st_val,
                "voiced_prob": round(float(voiced_prob[i]), 3),
                "f0_status": f0_stat,
                "spectral_flatness": round(float(flatness[i]), 4),
                "spectral_centroid_hz": round(float(centroid[i]), 1),
                "zcr": round(float(zcr[i]), 4),
                "onset_strength": round(float(onset_env[i]), 4),
            }
        )

    active_count = int(np.count_nonzero(in_vad))
    valid_f0_in_vad = int(np.count_nonzero(np.isfinite(f0_clean) & in_vad))
    dynamic_range_db = (
        round(float(np.percentile(speech_rms, 95) - np.percentile(speech_rms, 5)), 2)
        if speech_rms.size >= 5
        else 0.0
    )

    return {
        "sample_rate": sr,
        "duration_sec": round(duration_sec, 6),
        "hop_length": hop_length,
        "hop_ms": round(hop_sec * 1000.0, 2),
        "frame_count": n_frames,
        "baseline": {
            "noise_floor_dbfs_p15": round(noise_floor_db, 2),
            "voiced_rms_median_dbfs": round(voiced_rms_med, 2),
            "voiced_rms_std_db": round(voiced_rms_std, 2),
            "snr_estimate_db": round(voiced_rms_med - noise_floor_db, 2),
            "dynamic_range_p95_p5_db": dynamic_range_db,
            "f0_median_hz": round(f0_med_hz, 2) if f0_med_hz is not None else None,
            "f0_iqr_hz": round(f0_iqr_hz, 2) if f0_iqr_hz is not None else None,
            "valid_f0_ratio_in_active": round(valid_f0_in_vad / max(1, active_count), 4),
            "octave_jump_rejected_frames": int(np.count_nonzero(jump_invalid)),
            "median_onset_rate_per_voiced_sec": med_rate,
            "iqr_onset_rate_per_voiced_sec": iqr_rate,
            "rate_basis": "ACOUSTIC_SYLLABLE_RATE_PROXY_NOT_LINGUISTIC_WORDS_PER_SEC",
            "normalization_scope": "SAME_CLIP_VOICED_BASELINE_ONLY",
        },
        "onset_times_sec": onset_times,
        "onset_strengths": onset_strengths,
        "rate_curve": rate_curve,
        "frames": frames,
    }
