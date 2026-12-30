"""Speech event detection & honest UNKNOWN speaker candidate profiling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .frame_mapper import SourceFrameMap
from .persian_text import classify_word_flags, normalize_for_metric
from .vad import acoustic_band_features, load_pcm16_mono


def _make_event(
    *,
    source_id: str,
    event_id: str,
    fmap: SourceFrameMap,
    start_sec: float,
    end_sec: float,
    text_raw: str | None,
    text_display: str | None,
    event_type: str,
    source_origin: str,
    confidence: float | None,
    evidence_id: str | None,
    details: dict[str, Any] | None = None,
    review_status: str = "PENDING_REVIEW",
    speaker_label: str = "UNKNOWN",
) -> dict[str, Any]:
    tb = fmap.span_to_timebase(start_sec, end_sec)
    return {
        "event_id": event_id,
        "source_id": source_id,
        **tb,
        "text_raw": text_raw,
        "text_display": text_display,
        "event_type": event_type,
        "source_origin": source_origin,
        "speaker_label": speaker_label,
        "confidence": confidence,
        "evidence_id": evidence_id,
        "review_status": review_status,
        "details": details or {},
    }


def detect_speech_events(
    source_id: str,
    wav_path: Path,
    fmap: SourceFrameMap,
    vad_info: dict[str, Any],
    words: list[dict[str, Any]],
    cfg_events: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect pause, breath, hesitation, repetition, countdown, off-camera, and uncertain events.

    Returns (speech_events, speaker_candidates).
    NEVER deletes audio/words or labels cameraman speech as confirmed without diarization/review.
    """
    samples, sr = load_pcm16_mono(wav_path)
    noise_floor = float(vad_info.get("noise_floor_dbfs", -60.0))
    short_min = float(cfg_events.get("pause_short_min_ms", 150))
    med_min = float(cfg_events.get("pause_medium_min_ms", 450))
    long_min = float(cfg_events.get("pause_long_min_ms", 900))
    low_conf_thr = float(cfg_events.get("low_confidence_threshold", 0.65))
    breath_min = float(cfg_events.get("breath_energy_dbfs_min", -52.0))
    breath_max = float(cfg_events.get("breath_energy_dbfs_max", -28.0))

    events: list[dict[str, Any]] = []
    ev_idx = 0

    def next_id(prefix: str) -> str:
        nonlocal ev_idx
        ev_idx += 1
        return f"{source_id}_{prefix}_{ev_idx:03d}"

    # 1. Gaps from raw Silero VAD: pauses, possible breaths, possible off-camera quiet speech.
    for gap in vad_info.get("raw_gaps") or []:
        dur_ms = float(gap["duration_ms"])
        rms = float(gap["rms_dbfs"])
        high_ratio = float(gap.get("high_band_ratio", 0.0))
        if dur_ms >= long_min:
            ptype = "pause_long"
        elif dur_ms >= med_min:
            ptype = "pause_medium"
        elif dur_ms >= short_min:
            ptype = "pause_short"
        else:
            continue

        events.append(
            _make_event(
                source_id=source_id,
                event_id=next_id("PAUSE"),
                fmap=fmap,
                start_sec=float(gap["start_sec"]),
                end_sec=float(gap["end_sec"]),
                text_raw=None,
                text_display=None,
                event_type=ptype,
                source_origin="silero_vad_gap_and_rms",
                confidence=0.8 if rms <= noise_floor + 6.0 else 0.55,
                evidence_id=None,
                details={
                    "duration_ms": dur_ms,
                    "position": gap.get("position"),
                    "rms_dbfs": rms,
                    "noise_floor_dbfs": noise_floor,
                    "high_band_ratio": high_ratio,
                },
            )
        )

        # Breath candidate: broadband/high-band moderate energy above noise floor inside a gap.
        if breath_min <= rms <= breath_max and rms >= noise_floor + 4.0 and high_ratio >= 0.15 and dur_ms <= 1200.0:
            events.append(
                _make_event(
                    source_id=source_id,
                    event_id=next_id("BREATH"),
                    fmap=fmap,
                    start_sec=float(gap["start_sec"]),
                    end_sec=float(gap["end_sec"]),
                    text_raw=None,
                    text_display=None,
                    event_type="possible_breath_candidate",
                    source_origin="gap_band_energy_heuristic",
                    confidence=0.35,
                    evidence_id=None,
                    details={"rms_dbfs": rms, "high_band_ratio": high_ratio, "note": "acoustic candidate; requires human listening"},
                )
            )
        # Possible quiet off-camera / background voice inside a gap (NEVER confirmed cameraman!).
        elif rms > noise_floor + 10.0 and dur_ms >= 250.0:
            events.append(
                _make_event(
                    source_id=source_id,
                    event_id=next_id("OFFCAM"),
                    fmap=fmap,
                    start_sec=float(gap["start_sec"]),
                    end_sec=float(gap["end_sec"]),
                    text_raw=None,
                    text_display=None,
                    event_type="possible_offcamera_voice_candidate",
                    source_origin="gap_energy_above_floor_heuristic",
                    confidence=0.3,
                    evidence_id=None,
                    details={
                        "rms_dbfs": rms,
                        "above_floor_db": round(rms - noise_floor, 2),
                        "note": "No diarization model enabled; speaker is UNKNOWN — verify if cameraman or noise.",
                    },
                )
            )

    # 2. Lexical & confidence events over words.
    norm_tokens = [normalize_for_metric(w["text_raw"]) for w in words]
    duration_sec = samples.size / sr

    for i, w in enumerate(words):
        flags = classify_word_flags(w["text_raw"])
        conf = w.get("probability")
        ws = float(w["start_sec"])
        we = float(w["end_sec"])

        if conf is not None and conf < low_conf_thr:
            events.append(
                _make_event(
                    source_id=source_id,
                    event_id=next_id("LOWCONF"),
                    fmap=fmap,
                    start_sec=ws,
                    end_sec=we,
                    text_raw=w["text_raw"],
                    text_display=w.get("text_display"),
                    event_type="low_confidence_or_uncertain_word",
                    source_origin=str(w.get("source_origin")),
                    confidence=conf,
                    evidence_id=None,
                    details={"threshold": low_conf_thr, "alignment_status": w.get("alignment_status")},
                )
            )

        if "possible_filler" in flags:
            events.append(
                _make_event(
                    source_id=source_id,
                    event_id=next_id("HESIT"),
                    fmap=fmap,
                    start_sec=ws,
                    end_sec=we,
                    text_raw=w["text_raw"],
                    text_display=w.get("text_display"),
                    event_type="hesitation_filler_candidate",
                    source_origin="persian_lexical_rule",
                    confidence=0.5,
                    evidence_id=None,
                    details={"word_confidence": conf},
                )
            )

        if "countdown_or_number_cue" in flags:
            near_edge = ws <= 3.0 or we >= max(0.0, duration_sec - 2.5)
            prev_is_cue = i > 0 and "countdown_or_number_cue" in classify_word_flags(words[i - 1]["text_raw"])
            next_is_cue = i + 1 < len(words) and "countdown_or_number_cue" in classify_word_flags(words[i + 1]["text_raw"])
            is_seq = prev_is_cue or next_is_cue
            events.append(
                _make_event(
                    source_id=source_id,
                    event_id=next_id("COUNT"),
                    fmap=fmap,
                    start_sec=ws,
                    end_sec=we,
                    text_raw=w["text_raw"],
                    text_display=w.get("text_display"),
                    event_type="countdown_or_crew_cue_candidate" if (near_edge or is_seq) else "number_or_cue_flag",
                    source_origin="persian_lexical_rule_and_sequence" if is_seq else "persian_lexical_rule_and_position",
                    confidence=0.6 if is_seq else (0.45 if near_edge else 0.35),
                    evidence_id=None,
                    details={"near_clip_edge": near_edge, "in_countdown_sequence": is_seq, "note": "Do NOT auto-delete without human review."},
                )
            )

        if "contains_number" in flags or "important_name_or_claim_term" in flags:
            events.append(
                _make_event(
                    source_id=source_id,
                    event_id=next_id("CLAIM"),
                    fmap=fmap,
                    start_sec=ws,
                    end_sec=we,
                    text_raw=w["text_raw"],
                    text_display=w.get("text_display"),
                    event_type="important_name_number_or_claim_review",
                    source_origin="persian_entity_flag",
                    confidence=conf,
                    evidence_id=None,
                    details={"flags": flags, "note": "Requires human verification before entering edit engine."},
                )
            )

        # Adjacent repetition / stutter restart check.
        if i > 0 and norm_tokens[i] and norm_tokens[i] == norm_tokens[i - 1]:
            events.append(
                _make_event(
                    source_id=source_id,
                    event_id=next_id("REPEAT"),
                    fmap=fmap,
                    start_sec=float(words[i - 1]["start_sec"]),
                    end_sec=we,
                    text_raw=f"{words[i - 1]['text_raw']} {w['text_raw']}",
                    text_display=None,
                    event_type="repetition_or_stutter_candidate",
                    source_origin="adjacent_token_match",
                    confidence=0.6,
                    evidence_id=None,
                    details={"normalized_token": norm_tokens[i]},
                )
            )
        # 2-gram immediate restart check.
        if (
            i >= 3
            and norm_tokens[i - 3 : i - 1] == norm_tokens[i - 1 : i + 1]
            and all(norm_tokens[i - 1 : i + 1])
        ):
            phrase = " ".join(x["text_raw"] for x in words[i - 3 : i + 1])
            events.append(
                _make_event(
                    source_id=source_id,
                    event_id=next_id("RESTART"),
                    fmap=fmap,
                    start_sec=float(words[i - 3]["start_sec"]),
                    end_sec=we,
                    text_raw=phrase,
                    text_display=None,
                    event_type="phrase_restart_candidate",
                    source_origin="bigram_repetition_match",
                    confidence=0.65,
                    evidence_id=None,
                    details={"repeated_bigram": norm_tokens[i - 1 : i + 1]},
                )
            )

        # Unaligned word warning.
        if w.get("alignment_status") != "ALIGNED":
            events.append(
                _make_event(
                    source_id=source_id,
                    event_id=next_id("UNALIGN"),
                    fmap=fmap,
                    start_sec=ws,
                    end_sec=we,
                    text_raw=w["text_raw"],
                    text_display=w.get("text_display"),
                    event_type="unaligned_word_timing",
                    source_origin="whisperx_vs_asr_check",
                    confidence=conf,
                    evidence_id=None,
                    details={"alignment_status": w.get("alignment_status"), "issue": w.get("alignment_issue")},
                )
            )
        elif (
            w.get("start_delta_vs_asr_ms") is not None
            and abs(float(w["start_delta_vs_asr_ms"])) >= 1500.0
        ):
            events.append(
                _make_event(
                    source_id=source_id,
                    event_id=next_id("ALJUMP"),
                    fmap=fmap,
                    start_sec=ws,
                    end_sec=we,
                    text_raw=w["text_raw"],
                    text_display=w.get("text_display"),
                    event_type="alignment_jump_anomaly",
                    source_origin="whisperx_vs_asr_check",
                    confidence=conf,
                    evidence_id=None,
                    details={
                        "start_delta_vs_asr_ms": w.get("start_delta_vs_asr_ms"),
                        "raw_asr_start_sec": w.get("raw_asr_start_sec"),
                        "aligned_start_sec": ws,
                        "note": "Large ASR-vs-Forced-Alignment divergence (common on repeated takes); requires human verification.",
                    },
                )
            )

    # 3. Speaker candidates: purely acoustic features per VAD raw segment; ALL labeled UNKNOWN.
    speaker_candidates: list[dict[str, Any]] = []
    centroids: list[float] = []
    seg_feats: list[dict[str, Any]] = []
    for s_idx, seg in enumerate(vad_info.get("raw_segments") or []):
        ss, se = float(seg["start_sec"]), float(seg["end_sec"])
        s_samp = samples[int(round(ss * sr)) : int(round(se * sr))]
        feats = acoustic_band_features(s_samp, sr)
        centroids.append(feats["spectral_centroid_hz"])
        seg_feats.append({"idx": s_idx, "start_sec": ss, "end_sec": se, **feats})

    median_centroid = sorted(centroids)[len(centroids) // 2] if centroids else 0.0
    for sf in seg_feats:
        shift_hz = round(sf["spectral_centroid_hz"] - median_centroid, 1)
        is_outlier = abs(shift_hz) >= 450.0 or sf["rms_dbfs"] < noise_floor + 12.0
        tb = fmap.span_to_timebase(sf["start_sec"], sf["end_sec"])
        speaker_candidates.append(
            {
                "candidate_id": f"{source_id}_SPK_{sf['idx'] + 1:03d}",
                "source_id": source_id,
                **tb,
                "speaker_label": "UNKNOWN",
                "diarization_method": "NONE_ACOUSTIC_SHIFT_FLAG_ONLY",
                "pyannote_used": False,
                "rms_dbfs": sf["rms_dbfs"],
                "spectral_centroid_hz": sf["spectral_centroid_hz"],
                "centroid_shift_vs_clip_median_hz": shift_hz,
                "zcr": sf["zcr"],
                "possible_different_speaker_or_distance_flag": is_outlier,
                "confidence": None,
                "evidence_id": None,
                "review_status": "PENDING_REVIEW",
                "note": "No gated diarization model used; acoustic shift alone does NOT identify speaker.",
            }
        )
        if is_outlier and sf["end_sec"] - sf["start_sec"] >= 0.2:
            events.append(
                _make_event(
                    source_id=source_id,
                    event_id=next_id("SPKSHIFT"),
                    fmap=fmap,
                    start_sec=sf["start_sec"],
                    end_sec=sf["end_sec"],
                    text_raw=None,
                    text_display=None,
                    event_type="possible_overlap_or_acoustic_shift_candidate",
                    source_origin="vad_segment_spectral_centroid_shift",
                    confidence=0.25,
                    evidence_id=None,
                    details={
                        "centroid_shift_hz": shift_hz,
                        "rms_dbfs": sf["rms_dbfs"],
                        "note": "Could be mic distance, pitch shift, overlap, or off-camera voice; UNKNOWN speaker.",
                    },
                )
            )

    events.sort(key=lambda e: (e["start_sec"], e["end_sec"], e["event_id"]))
    return events, speaker_candidates
