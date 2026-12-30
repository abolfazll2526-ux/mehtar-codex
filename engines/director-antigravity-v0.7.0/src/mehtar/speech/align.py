"""WhisperX Persian forced alignment wrapper preserving every raw ASR word."""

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


def load_persian_align_model(
    model_name: str = "jonatasgrosman/wav2vec2-large-xlsr-53-persian",
    language_code: str = "fa",
    device: str = "cpu",
):
    """Load WhisperX CTC alignment model for Persian on CPU (ungated Apache-2.0)."""
    import whisperx.alignment as wx_align

    return wx_align.load_align_model(
        language_code=language_code,
        device=device,
        model_name=model_name,
    )


def align_segments_persian(
    asr_result: dict[str, Any],
    wav_path: Path,
    align_model: Any,
    align_metadata: dict[str, Any],
    device: str = "cpu",
) -> dict[str, Any]:
    """Run WhisperX forced alignment and compare word boundaries vs raw Faster-Whisper.

    CRITICAL INVARIANT:
    Never drops a raw word if WhisperX skips digits, punctuation, or OOV glyphs.
    Unaligned words fall back to Faster-Whisper timing with `alignment_status="ESTIMATED"`.
    """
    import whisperx.alignment as wx_align

    samples, sr = load_pcm16_mono(wav_path)
    duration_sec = samples.size / sr
    if sr != 16000:
        raise ValueError(f"WhisperX alignment expects 16kHz audio, got {sr}Hz")

    raw_segments = asr_result["segments"]
    raw_words = asr_result["words"]
    if not raw_segments:
        return {
            "status": "NO_SPEECH_SEGMENTS",
            "wall_sec": 0.0,
            "rtf": 0.0,
            "aligned_word_count": 0,
            "estimated_word_count": 0,
            "not_assessed_word_count": 0,
            "words": [],
            "delta_stats": {
                "abs_start_delta_ms": _summarize_deltas([]),
                "abs_end_delta_ms": _summarize_deltas([]),
                "signed_start_delta_ms_mean": None,
                "signed_end_delta_ms_mean": None,
            },
        }

    # Guard against runaway ASR repetition loops stalling CTC backtracking on CPU.
    wx_input = []
    skipped_seg_indices: set[int] = set()
    for seg in raw_segments:
        if not seg.get("text_raw"):
            continue
        cr = float(seg.get("compression_ratio", 0.0) or 0.0)
        if cr > 2.6:
            skipped_seg_indices.add(int(seg["segment_index"]))
            continue
        wx_input.append({"start": seg["start_sec"], "end": seg["end_sec"], "text": seg["text_raw"]})

    t0 = time.perf_counter()
    if wx_input:
        wx_out = wx_align.align(
            wx_input,
            align_model,
            align_metadata,
            samples,
            device=device,
            return_char_alignments=False,
        )
    else:
        wx_out = {"segments": []}
    elapsed = round(time.perf_counter() - t0, 4)

    # Flatten WhisperX aligned words preserving segment association.
    wx_words: list[dict[str, Any]] = []
    for seg_i, seg in enumerate(wx_out.get("segments") or []):
        for w in seg.get("words") or []:
            wx_words.append({"segment_index": seg_i, **w})

    merged_words: list[dict[str, Any]] = []
    abs_start_deltas: list[float] = []
    abs_end_deltas: list[float] = []
    signed_start_deltas: list[float] = []
    signed_end_deltas: list[float] = []
    aligned_count = 0
    estimated_count = 0
    not_assessed_count = 0

    wx_cursor = 0
    for rw in raw_words:
        matched: dict[str, Any] | None = None
        # Look ahead a tiny window in wx_words for exact token match.
        target = rw["text_raw"].strip()
        for probe_idx in range(wx_cursor, min(len(wx_words), wx_cursor + 4)):
            cand_text = str(wx_words[probe_idx].get("word", "")).strip()
            if cand_text == target:
                matched = wx_words[probe_idx]
                wx_cursor = probe_idx + 1
                break

        w_start_raw = rw.get("start_sec")
        w_end_raw = rw.get("end_sec")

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
            a_score = (
                round(float(matched["score"]), 4)
                if matched.get("score") is not None and math.isfinite(float(matched["score"]))
                else None
            )
            aligned_count += 1
            start_delta_ms = None
            end_delta_ms = None
            if w_start_raw is not None:
                start_delta_ms = round((a_start - float(w_start_raw)) * 1000.0, 2)
                signed_start_deltas.append(start_delta_ms)
                abs_start_deltas.append(abs(start_delta_ms))
            if w_end_raw is not None:
                end_delta_ms = round((a_end - float(w_end_raw)) * 1000.0, 2)
                signed_end_deltas.append(end_delta_ms)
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
                    "timing_source": "whisperx_wav2vec2_fa",
                    "start_delta_vs_asr_ms": start_delta_ms,
                    "end_delta_vs_asr_ms": end_delta_ms,
                }
            )
        elif w_start_raw is not None and w_end_raw is not None:
            estimated_count += 1
            issue = (
                "skipped_alignment_high_compression_ratio_repetition_suspect"
                if int(rw.get("segment_index", -1)) in skipped_seg_indices
                else "whisperx_token_unmatched_or_missing_timestamp"
            )
            merged_words.append(
                {
                    **rw,
                    "raw_asr_start_sec": w_start_raw,
                    "raw_asr_end_sec": w_end_raw,
                    "alignment_score": None,
                    "alignment_status": "ESTIMATED",
                    "alignment_issue": issue,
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
                    "alignment_issue": "both_asr_and_alignment_missing_timestamp",
                    "start_delta_vs_asr_ms": None,
                    "end_delta_vs_asr_ms": None,
                }
            )

    return {
        "status": "OK",
        "model_name": align_metadata.get("model_name") or "jonatasgrosman/wav2vec2-large-xlsr-53-persian",
        "wall_sec": elapsed,
        "rtf": round(elapsed / duration_sec, 4) if duration_sec > 0 else None,
        "raw_word_count": len(raw_words),
        "whisperx_returned_word_count": len(wx_words),
        "aligned_word_count": aligned_count,
        "estimated_word_count": estimated_count,
        "not_assessed_word_count": not_assessed_count,
        "words": merged_words,
        "delta_stats": {
            "abs_start_delta_ms": _summarize_deltas(abs_start_deltas),
            "abs_end_delta_ms": _summarize_deltas(abs_end_deltas),
            "signed_start_delta_ms_mean": round(float(np.mean(signed_start_deltas)), 2) if signed_start_deltas else None,
            "signed_end_delta_ms_mean": round(float(np.mean(signed_end_deltas)), 2) if signed_end_deltas else None,
        },
    }
