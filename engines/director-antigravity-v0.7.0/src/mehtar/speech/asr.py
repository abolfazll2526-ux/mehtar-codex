"""Faster-Whisper CPU INT8 runner for Persian verbatim transcription."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

from .vad import load_pcm16_mono


def transcribe_file_faster_whisper(
    model: WhisperModel,
    model_id: str,
    wav_path: Path,
    language: str = "fa",
    beam_size: int = 5,
    best_of: int = 5,
    temperature: float | tuple[float, ...] | list[float] = (0.0, 0.2, 0.4, 0.6),
    condition_on_previous_text: bool = False,
    compression_ratio_threshold: float = 2.2,
    log_prob_threshold: float = -1.0,
    no_speech_threshold: float = 0.6,
    repetition_penalty: float = 1.05,
    vad_segments: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Transcribe mono 16kHz PCM audio preserving verbatim Persian words & timestamps.

    If `vad_segments` is provided, transcribes each padded VAD chunk independently
    and shifts word/segment timestamps cleanly back to source timebase.
    """
    samples, sr = load_pcm16_mono(wav_path)
    duration_sec = samples.size / sr
    t0 = time.perf_counter()

    temp_arg: float | list[float] = (
        list(temperature) if isinstance(temperature, (tuple, list)) else float(temperature)
    )
    chunks: list[tuple[float, float]] = (
        vad_segments if vad_segments else [(0.0, duration_sec)]
    )
    out_segments: list[dict[str, Any]] = []
    out_words: list[dict[str, Any]] = []
    seg_counter = 0

    for chunk_start, chunk_end in chunks:
        s_idx = max(0, int(round(chunk_start * sr)))
        e_idx = min(samples.size, int(round(chunk_end * sr)))
        if e_idx <= s_idx:
            continue
        chunk_audio = samples[s_idx:e_idx]
        offset_sec = s_idx / sr

        segments_gen, info = model.transcribe(
            chunk_audio,
            language=language,
            task="transcribe",
            beam_size=beam_size,
            best_of=best_of,
            temperature=temp_arg,
            condition_on_previous_text=condition_on_previous_text,
            compression_ratio_threshold=compression_ratio_threshold,
            log_prob_threshold=log_prob_threshold,
            no_speech_threshold=no_speech_threshold,
            repetition_penalty=repetition_penalty,
            word_timestamps=True,
            vad_filter=False,  # We control VAD explicitly outside ASR for auditability.
        )

        for seg in segments_gen:
            seg_words: list[dict[str, Any]] = []
            for w in seg.words or []:
                token = (w.word or "").strip()
                if not token:
                    continue
                ws = round(offset_sec + float(w.start), 4)
                we = round(offset_sec + float(w.end), 4)
                prob = round(float(w.probability), 4) if w.probability is not None else None
                w_rec = {
                    "word_index": len(out_words),
                    "segment_index": seg_counter,
                    "text_raw": token,
                    "start_sec": ws,
                    "end_sec": we,
                    "probability": prob,
                    "timing_source": f"faster_whisper_{model_id}_int8",
                    "alignment_status": "ESTIMATED",
                }
                seg_words.append(w_rec)
                out_words.append(w_rec)

            seg_text = (seg.text or "").strip()
            if not seg_text and not seg_words:
                continue
            out_segments.append(
                {
                    "segment_index": seg_counter,
                    "start_sec": round(offset_sec + float(seg.start), 4),
                    "end_sec": round(offset_sec + float(seg.end), 4),
                    "text_raw": seg_text,
                    "avg_logprob": round(float(seg.avg_logprob), 4),
                    "no_speech_prob": round(float(seg.no_speech_prob), 4),
                    "compression_ratio": round(float(seg.compression_ratio), 4),
                    "word_count": len(seg_words),
                    "chunk_offset_sec": round(offset_sec, 4),
                    "language_detected": getattr(info, "language", language),
                    "language_probability": round(float(getattr(info, "language_probability", 0.0)), 4),
                }
            )
            seg_counter += 1

    elapsed = round(time.perf_counter() - t0, 4)
    rtf = round(elapsed / duration_sec, 4) if duration_sec > 0 else None
    full_raw = " ".join(s["text_raw"] for s in out_segments if s["text_raw"]).strip()

    return {
        "model_id": model_id,
        "compute_type": "int8",
        "device": "cpu",
        "vad_mode": "silero_padded_chunks" if vad_segments else "full_clip",
        "duration_sec": round(duration_sec, 6),
        "wall_sec": elapsed,
        "rtf": rtf,
        "text_raw": full_raw,
        "segments": out_segments,
        "words": out_words,
    }


def load_faster_whisper_model(model_id: str, cpu_threads: int = 4) -> WhisperModel:
    return WhisperModel(
        model_id,
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
    )
