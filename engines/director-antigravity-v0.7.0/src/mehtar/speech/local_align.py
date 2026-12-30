"""Locally constrained WhisperX forced alignment preventing multi-second jumps.

Each ASR segment is sliced into its own local waveform window `[seg_start - pad,
seg_end + pad]` before calling CTC alignment, so repeated takes elsewhere in a
30-second rush CANNOT pull word timestamps across seconds. In addition, any aligned
word shifting beyond `max_align_shift_ms` vs raw Faster-Whisper is rejected and
kept as `ESTIMATED` with explicit provenance.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .vad import load_pcm16_mono


def _summarize_deltas(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "median_ms": None, "p95_ms": None, "max_ms": None, "mean_ms": None}
    arr = np.array(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
    }


def align_segments_locally(
    asr_result: dict[str, Any],
    wav_path: Path,
    align_model: Any,
    align_metadata: dict[str, Any],
    device: str = "cpu",
    local_chunk_pad_ms: float = 200.0,
    max_align_shift_ms: float = 1200.0,
    min_segment_dur_ms: float = 80.0,
) -> dict[str, Any]:
    """Run WhisperX forced alignment independently per local segment window."""
    import whisperx.alignment as wx_align

    samples, sr = load_pcm16_mono(wav_path)
    if sr != 16000:
        raise ValueError(f"Expected 16kHz mono audio, got {sr}Hz")
    total_dur = samples.size / sr
    pad_sec = max(0.0, local_chunk_pad_ms / 1000.0)
    min_dur_sec = max(0.02, min_segment_dur_ms / 1000.0)

    raw_segments = asr_result["segments"]
    raw_words = asr_result["words"]
    words_by_seg: dict[int, list[dict[str, Any]]] = {}
    for w in raw_words:
        words_by_seg.setdefault(int(w["segment_index"]), []).append(w)

    t0 = time.perf_counter()
    merged_words: list[dict[str, Any]] = []
    abs_start_deltas: list[float] = []
    abs_end_deltas: list[float] = []
    aligned_count = 0
    estimated_count = 0
    rejected_jump_count = 0
    not_assessed_count = 0

    for seg in raw_segments:
        seg_idx = int(seg["segment_index"])
        seg_words = words_by_seg.get(seg_idx, [])
        if not seg_words:
            continue
        cr = float(seg.get("compression_ratio", 0.0) or 0.0)
        seg_s = float(seg["start_sec"])
        seg_e = float(seg["end_sec"])
        win_s = max(0.0, seg_s - pad_sec)
        win_e = min(total_dur, seg_e + pad_sec)

        wx_words: list[dict[str, Any]] = []
        skip_reason: str | None = None
        if cr > 2.6:
            skip_reason = "skipped_high_compression_ratio_repetition_suspect"
        elif (win_e - win_s) < min_dur_sec or not (seg.get("text_raw") or "").strip():
            skip_reason = "skipped_segment_too_short_or_empty"
        else:
            s_idx = int(round(win_s * sr))
            e_idx = min(samples.size, int(round(win_e * sr)))
            local_audio = samples[s_idx:e_idx]
            offset = s_idx / sr
            local_input = [
                {
                    "start": max(0.0, seg_s - offset),
                    "end": max(0.01, min(local_audio.size / sr, seg_e - offset)),
                    "text": seg["text_raw"],
                }
            ]
            wx_out = wx_align.align(
                local_input,
                align_model,
                align_metadata,
                local_audio,
                device=device,
                return_char_alignments=False,
            )
            for out_seg in wx_out.get("segments") or []:
                for w in out_seg.get("words") or []:
                    shifted = dict(w)
                    if shifted.get("start") is not None and math.isfinite(float(shifted["start"])):
                        shifted["start"] = float(shifted["start"]) + offset
                    if shifted.get("end") is not None and math.isfinite(float(shifted["end"])):
                        shifted["end"] = float(shifted["end"]) + offset
                    wx_words.append(shifted)

        wx_cursor = 0
        for rw in seg_words:
            w_start_raw = rw.get("start_sec")
            w_end_raw = rw.get("end_sec")
            target = str(rw["text_raw"]).strip()

            matched = None
            if skip_reason is None:
                for probe_idx in range(wx_cursor, min(len(wx_words), wx_cursor + 4)):
                    if str(wx_words[probe_idx].get("word", "")).strip() == target:
                        matched = wx_words[probe_idx]
                        wx_cursor = probe_idx + 1
                        break

            if (
                matched is not None
                and matched.get("start") is not None
                and matched.get("end") is not None
                and math.isfinite(float(matched["start"]))
                and math.isfinite(float(matched["end"]))
                and float(matched["end"]) >= float(matched["start"])
            ):
                a_start = round(float(matched["start"]), 4)
                a_end = round(float(matched["end"]), 4)
                start_delta_ms = round((a_start - float(w_start_raw)) * 1000.0, 2) if w_start_raw is not None else None
                end_delta_ms = round((a_end - float(w_end_raw)) * 1000.0, 2) if w_end_raw is not None else None
                start_exceeded = start_delta_ms is not None and abs(start_delta_ms) > max_align_shift_ms
                end_exceeded = end_delta_ms is not None and abs(end_delta_ms) > max_align_shift_ms
                if start_exceeded or end_exceeded:
                    rejected_jump_count += 1
                    estimated_count += 1
                    reason_delta = start_delta_ms if start_exceeded else end_delta_ms
                    merged_words.append(
                        {
                            **rw,
                            "raw_asr_start_sec": w_start_raw,
                            "raw_asr_end_sec": w_end_raw,
                            "alignment_score": None,
                            "alignment_status": "ESTIMATED",
                            "alignment_issue": f"rejected_alignment_jump_exceeded_{int(max_align_shift_ms)}ms:{reason_delta}ms",
                            "start_delta_vs_asr_ms": start_delta_ms,
                            "end_delta_vs_asr_ms": end_delta_ms,
                        }
                    )
                    continue
                # Clamp strictly inside local window bounds.
                a_start = round(max(win_s, min(win_e, a_start)), 4)
                a_end = round(max(a_start, min(win_e, a_end)), 4)
                a_score = (
                    round(float(matched["score"]), 4)
                    if matched.get("score") is not None and math.isfinite(float(matched["score"]))
                    else None
                )
                aligned_count += 1
                if start_delta_ms is not None:
                    abs_start_deltas.append(abs(start_delta_ms))
                if end_delta_ms is not None:
                    abs_end_deltas.append(abs(end_delta_ms))
                merged_words.append(
                    {
                        **rw,
                        "raw_asr_start_sec": w_start_raw,
                        "raw_asr_end_sec": w_end_raw,
                        "start_sec": a_start,
                        "end_sec": a_end,
                        "alignment_score": a_score,
                        "alignment_status": "ALIGNED",
                        "alignment_issue": None,
                        "timing_source": "whisperx_local_wav2vec2_fa",
                        "local_window_sec": [round(win_s, 4), round(win_e, 4)],
                        "start_delta_vs_asr_ms": start_delta_ms,
                        "end_delta_vs_asr_ms": end_delta_ms,
                    }
                )
            elif w_start_raw is not None and w_end_raw is not None:
                estimated_count += 1
                merged_words.append(
                    {
                        **rw,
                        "raw_asr_start_sec": w_start_raw,
                        "raw_asr_end_sec": w_end_raw,
                        "alignment_score": None,
                        "alignment_status": "ESTIMATED",
                        "alignment_issue": skip_reason or "whisperx_local_token_unmatched_or_nan",
                        "local_window_sec": [round(win_s, 4), round(win_e, 4)],
                        "start_delta_vs_asr_ms": None,
                        "end_delta_vs_asr_ms": None,
                    }
                )
            else:
                not_assessed_count += 1
                merged_words.append(
                    {
                        **rw,
                        "raw_asr_start_sec": w_start_raw,
                        "raw_asr_end_sec": w_end_raw,
                        "alignment_score": None,
                        "alignment_status": "NOT_ASSESSED",
                        "alignment_issue": "both_asr_and_local_alignment_missing_timestamp",
                        "local_window_sec": [round(win_s, 4), round(win_e, 4)],
                        "start_delta_vs_asr_ms": None,
                        "end_delta_vs_asr_ms": None,
                    }
                )

    elapsed = round(time.perf_counter() - t0, 4)
    return {
        "status": "OK",
        "mode": "local_segment_window",
        "local_chunk_pad_ms": local_chunk_pad_ms,
        "max_align_shift_ms": max_align_shift_ms,
        "wall_sec": elapsed,
        "rtf": round(elapsed / total_dur, 4) if total_dur > 0 else None,
        "raw_word_count": len(raw_words),
        "aligned_word_count": aligned_count,
        "estimated_word_count": estimated_count,
        "rejected_jump_count": rejected_jump_count,
        "not_assessed_word_count": not_assessed_count,
        "words": merged_words,
        "delta_stats": {
            "abs_start_delta_ms": _summarize_deltas(abs_start_deltas),
            "abs_end_delta_ms": _summarize_deltas(abs_end_deltas),
        },
    }
