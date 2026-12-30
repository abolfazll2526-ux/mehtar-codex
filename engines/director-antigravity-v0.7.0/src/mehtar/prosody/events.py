"""Acoustic rhythm event detector, UNKNOWN quarantine, and non-destructive cue proposals.

Strict invariants:
- NO unverified ASR text used.
- Loudness is NOT claimed to be semantic emphasis.
- Pitch excursion is NOT claimed to be emotion or intent.
- Speaker identity is ALWAYS `UNKNOWN`.
- Editorial cues are strictly `PROPOSAL_ONLY_NO_EFFECT_OR_CUT_APPLIED` (`applied: false`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..speech.frame_mapper import SourceFrameMap


def _make_rec(
    *,
    source_id: str,
    event_id: str,
    fmap: SourceFrameMap,
    start_sec: float,
    end_sec: float,
    event_type: str,
    category: str,
    confidence: float | None,
    details: dict[str, Any],
    speaker_status: str = "UNKNOWN",
    applied: bool = False,
) -> dict[str, Any]:
    tb = fmap.span_to_timebase(start_sec, max(end_sec, start_sec + 0.01))
    return {
        "event_id": event_id,
        "source_id": source_id,
        "category": category,
        "event_type": event_type,
        **tb,
        "speaker_label": speaker_status,
        "confidence": confidence,
        "semantic_emphasis_status": "NOT_ASSESSED",
        "emotion_intent_status": "NOT_ASSESSED",
        "applied": applied,
        "editorial_decision": "PROPOSAL_ONLY_NO_EFFECT_OR_CUT_APPLIED",
        "evidence_id": None,
        "review_status": "PENDING_REVIEW",
        "details": details,
    }


def _runs(flags: list[bool], min_len: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start: int | None = None
    for i, v in enumerate(flags):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    if start is not None and len(flags) - start >= min_len:
        out.append((start, len(flags)))
    return out


def detect_prosody_events_and_cues(
    *,
    source_id: str,
    prosody: dict[str, Any],
    raw_vad_info: dict[str, Any] | None,
    fmap: SourceFrameMap,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (rhythm_events, emphasis_and_editorial_cues, non_event_controls)."""
    frames = prosody["frames"]
    base = prosody["baseline"]
    ev_cfg = cfg["events"]
    vad_pol = cfg["vad_policy"]
    noise_floor = float(base["noise_floor_dbfs_p15"])
    voiced_rms_med = float(base["voiced_rms_median_dbfs"])
    f0_med_hz = base["f0_median_hz"]
    med_rate = base["median_onset_rate_per_voiced_sec"]
    hop_sec = float(prosody["hop_ms"]) / 1000.0
    duration_sec = float(prosody["duration_sec"])

    events: list[dict[str, Any]] = []
    cues: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    seq = 0

    def next_id(prefix: str) -> str:
        nonlocal seq
        seq += 1
        return f"{source_id}_PR_{prefix}_{seq:03d}"

    # --- 1. Acoustic pauses, possible breaths, possible off-camera/background bursts, VAD edge checks ---
    raw_gaps = (raw_vad_info or {}).get("raw_gaps") or []
    raw_spans = [(float(s["start_sec"]), float(s["end_sec"])) for s in (raw_vad_info or {}).get("raw_segments") or []]
    short_min = float(ev_cfg.get("pause_short_min_ms", 150.0))
    med_min = float(ev_cfg.get("pause_medium_min_ms", 450.0))
    long_min = float(ev_cfg.get("pause_long_min_ms", 900.0))
    edge_clip_db = float(vad_pol.get("edge_clip_above_floor_db", 6.0))
    offcam_db = float(ev_cfg.get("offcamera_above_floor_db", 10.0))
    b_min_db = float(ev_cfg.get("breath_min_above_floor_db", 4.0))
    b_max_db = float(ev_cfg.get("breath_max_above_floor_db", 18.0))
    b_hi_min = float(ev_cfg.get("breath_high_band_ratio_min", 0.15))

    for g in raw_gaps:
        gs, ge = float(g["start_sec"]), float(g["end_sec"])
        dur_ms = float(g["duration_ms"])
        g_rms = float(g["rms_dbfs"])
        g_hi = float(g.get("high_band_ratio", 0.0))
        above_floor = round(g_rms - noise_floor, 2)

        if dur_ms >= long_min:
            ptype = "pause_long"
        elif dur_ms >= med_min:
            ptype = "pause_medium"
        elif dur_ms >= short_min:
            ptype = "pause_short"
        else:
            continue

        events.append(
            _make_rec(
                source_id=source_id, event_id=next_id("PAUSE"), fmap=fmap,
                start_sec=gs, end_sec=ge, event_type=ptype, category="rhythm",
                confidence=0.82 if above_floor <= 6.0 else 0.55,
                details={"duration_ms": dur_ms, "position": g.get("position"), "rms_dbfs": g_rms, "above_floor_db": above_floor},
            )
        )

        # Phrase boundary candidate before meaningful inter-speech/trailing pauses.
        if dur_ms >= float(ev_cfg.get("phrase_min_pause_ms", 220.0)) and g.get("position") in {"inter_speech", "trailing"}:
            pb_s = max(0.0, gs - 0.18)
            pb_e = min(duration_sec, gs + 0.06)
            events.append(
                _make_rec(
                    source_id=source_id, event_id=next_id("PHRASE"), fmap=fmap,
                    start_sec=pb_s, end_sec=pb_e, event_type="phrase_boundary_candidate", category="rhythm",
                    confidence=0.68,
                    details={"trailing_pause_ms": dur_ms, "note": "Acoustic phrase end candidate (no ASR text used)."},
                )
            )
            cues.append(
                _make_rec(
                    source_id=source_id, event_id=next_id("CUE_REF"), fmap=fmap,
                    start_sec=pb_s, end_sec=ge, event_type="candidate_reframe_point", category="editorial_cue",
                    confidence=0.58,
                    details={"trigger": "phrase_boundary_candidate", "trailing_pause_ms": dur_ms},
                )
            )

        # Separate UNKNOWN quarantine: possible breath vs possible off-camera/background burst.
        if b_min_db <= above_floor <= b_max_db and g_hi >= b_hi_min and dur_ms <= 1200.0:
            events.append(
                _make_rec(
                    source_id=source_id, event_id=next_id("BREATH"), fmap=fmap,
                    start_sec=gs, end_sec=ge, event_type="breath_candidate", category="rhythm",
                    confidence=0.38,
                    details={"rms_dbfs": g_rms, "above_floor_db": above_floor, "high_band_ratio": g_hi},
                )
            )
        elif above_floor >= offcam_db and dur_ms >= 200.0:
            events.append(
                _make_rec(
                    source_id=source_id, event_id=next_id("BGUNK"), fmap=fmap,
                    start_sec=gs, end_sec=ge, event_type="background_or_offcamera_energy_unknown",
                    category="unknown_quarantine", confidence=0.3,
                    details={
                        "rms_dbfs": g_rms,
                        "above_floor_db": above_floor,
                        "note": "Energy burst inside VAD gap; could be off-camera cue/countdown, breath, or room noise. Speaker is UNKNOWN.",
                    },
                )
            )

    # Check raw VAD edges for possible syllable clipping / split error -> UNKNOWN quarantine.
    times = np.array([f["t"] for f in frames], dtype=np.float64)
    rms_arr = np.array([f["rms_dbfs"] for f in frames], dtype=np.float64)
    for sp_s, sp_e in raw_spans:
        for side, edge_t, lo, hi in (
            ("start", sp_s, sp_s - 0.08, sp_s),
            ("end", sp_e, sp_e, sp_e + 0.08),
        ):
            if lo < 0.0 or hi > duration_sec:
                continue
            mask = (times >= lo) & (times <= hi)
            if np.any(mask):
                e_rms = float(np.mean(rms_arr[mask]))
                if e_rms - noise_floor >= edge_clip_db:
                    events.append(
                        _make_rec(
                            source_id=source_id, event_id=next_id("VADSPLIT"), fmap=fmap,
                            start_sec=lo, end_sec=hi, event_type="possible_vad_split_or_clipped_edge",
                            category="unknown_quarantine", confidence=0.45,
                            details={"edge_side": side, "edge_rms_dbfs": round(e_rms, 2), "above_floor_db": round(e_rms - noise_floor, 2)},
                        )
                    )

    # --- 2. Speech beat onsets (salient syllable accents) ---
    on_t = prosody["onset_times_sec"]
    on_s = prosody["onset_strengths"]
    if on_t and on_s:
        pct_thr = float(np.percentile(on_s, float(ev_cfg.get("beat_onset_percentile", 78.0))))
        min_gap = float(ev_cfg.get("beat_min_gap_sec", 0.22))
        last_beat_t = -999.0
        for t_sec, strg in zip(on_t, on_s):
            if strg >= pct_thr and (t_sec - last_beat_t) >= min_gap:
                last_beat_t = t_sec
                events.append(
                    _make_rec(
                        source_id=source_id, event_id=next_id("BEAT"), fmap=fmap,
                        start_sec=max(0.0, t_sec - 0.02), end_sec=min(duration_sec, t_sec + 0.08),
                        event_type="speech_beat_onset", category="rhythm",
                        confidence=round(min(0.85, 0.45 + 0.08 * (strg / max(0.5, pct_thr))), 2),
                        details={"onset_strength": strg, "threshold_p": round(pct_thr, 3)},
                    )
                )
                cues.append(
                    _make_rec(
                        source_id=source_id, event_id=next_id("CUE_TYP"), fmap=fmap,
                        start_sec=t_sec, end_sec=min(duration_sec, t_sec + 0.08),
                        event_type="candidate_typography_entry", category="editorial_cue",
                        confidence=0.52,
                        details={"trigger": "speech_beat_onset", "onset_strength": strg},
                    )
                )

    # --- 3. Acoustic emphasis peaks (normalized RMS + F0 excursion OR strong attack) ---
    # Strictly acoustic prominence; semantic emphasis & emotion are NOT_ASSESSED.
    rms_z_min = float(ev_cfg.get("emphasis_rms_z_min", 1.0))
    ddb_min = float(ev_cfg.get("emphasis_delta_db_min", 18.0))
    f0_st_min = float(ev_cfg.get("emphasis_f0_st_min", 1.8))
    emp_gap = float(ev_cfg.get("emphasis_min_gap_sec", 0.40))

    last_emp_t = -999.0
    for i, f in enumerate(frames):
        if not f["in_vad"] or f["spectral_flatness"] > 0.40 or f["rms_dbfs"] < -45.0:
            continue
        high_rms = f["rms_z"] >= rms_z_min
        high_attack = f["delta_db_per_sec"] >= ddb_min
        f0_excursion = f["f0_st_rel_med"] is not None and abs(float(f["f0_st_rel_med"])) >= f0_st_min
        # Require at least TWO acoustic prominence cues so loudness alone is never treated as emphasis!
        cue_votes = int(high_rms) + int(high_attack) + int(f0_excursion)
        if cue_votes >= 2 and (f["t"] - last_emp_t) >= emp_gap:
            last_emp_t = f["t"]
            # Find local peak energy frame within +120ms for exact SFX peak sync hook.
            win_hi = min(len(frames), i + 12)
            peak_i = max(range(i, win_hi), key=lambda k: frames[k]["rms_dbfs"])
            peak_t = frames[peak_i]["t"]
            conf = round(0.55 if cue_votes == 2 else 0.72, 2)
            eid = next_id("EMPH")
            emp_rec = _make_rec(
                source_id=source_id, event_id=eid, fmap=fmap,
                start_sec=f["t"], end_sec=min(duration_sec, peak_t + 0.12),
                event_type="acoustic_emphasis_peak", category="emphasis",
                confidence=conf,
                details={
                    "peak_sec": peak_t,
                    "rms_z": f["rms_z"],
                    "rms_rel_voiced_db": f["rms_rel_voiced_db"],
                    "delta_db_per_sec": f["delta_db_per_sec"],
                    "f0_st_rel_med": f["f0_st_rel_med"],
                    "f0_status": f["f0_status"],
                    "acoustic_cues_triggered": cue_votes,
                    "note": "Acoustic prominence ONLY (loudness != semantic emphasis; pitch != emotion).",
                },
            )
            events.append(emp_rec)
            cues.append(
                _make_rec(
                    source_id=source_id, event_id=next_id("CUE_MOT"), fmap=fmap,
                    start_sec=peak_t, end_sec=min(duration_sec, peak_t + 0.16),
                    event_type="candidate_element_motion", category="editorial_cue",
                    confidence=conf,
                    details={"trigger": eid, "peak_sec": peak_t},
                )
            )
            cues.append(
                _make_rec(
                    source_id=source_id, event_id=next_id("CUE_SFX"), fmap=fmap,
                    start_sec=peak_t, end_sec=min(duration_sec, peak_t + 0.04),
                    event_type="candidate_sound_effect_peak_sync", category="editorial_cue",
                    confidence=conf,
                    details={"trigger": eid, "sync_to": "acoustic_peak_not_file_start", "peak_sec": peak_t},
                )
            )

    # --- 4. Speech rate shifts (approximate onset-rate proxy) ---
    rel_thr = float(ev_cfg.get("rate_change_rel_ratio", 0.28))
    if med_rate is not None and med_rate > 0.5:
        for rc in prosody["rate_curve"]:
            ratio = (rc["onsets_per_voiced_sec"] - med_rate) / med_rate
            if abs(ratio) >= rel_thr:
                direction = "faster_than_clip_median" if ratio > 0 else "slower_than_clip_median"
                events.append(
                    _make_rec(
                        source_id=source_id, event_id=next_id("RATE"), fmap=fmap,
                        start_sec=rc["start_sec"], end_sec=rc["end_sec"],
                        event_type="speech_rate_change", category="rhythm",
                        confidence=0.58,
                        details={
                            "direction": direction,
                            "local_onsets_per_voiced_sec": rc["onsets_per_voiced_sec"],
                            "clip_median_rate": med_rate,
                            "relative_change": round(ratio, 3),
                            "basis": "ACOUSTIC_ONSET_RATE_PROXY",
                        },
                    )
                )

    # --- 5. UNKNOWN quarantine: noise, invalid F0 in loud speech, spectral shifts/overlap ---
    flat_thr = float(ev_cfg.get("noise_flatness_threshold", 0.45))
    snr_min = float(ev_cfg.get("noise_snr_min_db", 8.0))
    noise_flags = [
        bool(f["rms_dbfs"] > -55.0 and (f["spectral_flatness"] >= flat_thr or (f["in_vad"] and (f["rms_dbfs"] - noise_floor) < snr_min)))
        for f in frames
    ]
    for s_i, e_i in _runs(noise_flags, min_len=8):
        events.append(
            _make_rec(
                source_id=source_id, event_id=next_id("NOISE"), fmap=fmap,
                start_sec=frames[s_i]["t"], end_sec=frames[e_i - 1]["t"] + hop_sec,
                event_type="noise_or_high_floor_segment", category="unknown_quarantine",
                confidence=0.5,
                details={"mean_flatness": round(float(np.mean([frames[k]["spectral_flatness"] for k in range(s_i, e_i)])), 4)},
            )
        )

    f0_bad_flags = [
        bool(
            f["in_vad"]
            and (
                (f["rms_dbfs"] > -32.0 and f["f0_status"] == "UNKNOWN_LOW_VOICED_PROB")
                or (f["rms_dbfs"] > -40.0 and f["f0_status"] in {"UNKNOWN_OCTAVE_JUMP", "UNKNOWN_NOISY_OR_UNVOICED_CONSONANT"})
            )
        )
        for f in frames
    ]
    for s_i, e_i in _runs(f0_bad_flags, min_len=30):
        reasons = sorted({frames[k]["f0_status"] for k in range(s_i, e_i)})
        events.append(
            _make_rec(
                source_id=source_id, event_id=next_id("F0UNK"), fmap=fmap,
                start_sec=frames[s_i]["t"], end_sec=frames[e_i - 1]["t"] + hop_sec,
                event_type="f0_invalid_or_unreliable", category="unknown_quarantine",
                confidence=None,
                details={"reasons": reasons, "note": "Sustained F0 dropout/unreliability withheld as UNKNOWN; never interpolated as fact."},
            )
        )

    # Spectral centroid outlier windows inside active speech (possible overlap / off-camera / mic shift).
    act_centroids = [f["spectral_centroid_hz"] for f in frames if f["in_vad"] and f["rms_dbfs"] > -45.0]
    if len(act_centroids) >= 20:
        c_med = float(np.median(act_centroids))
        c_iqr = max(300.0, float(np.percentile(act_centroids, 75) - np.percentile(act_centroids, 25)))
        shift_flags = [
            bool(f["in_vad"] and f["rms_dbfs"] > -45.0 and abs(f["spectral_centroid_hz"] - c_med) > 2.2 * c_iqr)
            for f in frames
        ]
        for s_i, e_i in _runs(shift_flags, min_len=10):
            events.append(
                _make_rec(
                    source_id=source_id, event_id=next_id("OVLUNK"), fmap=fmap,
                    start_sec=frames[s_i]["t"], end_sec=frames[e_i - 1]["t"] + hop_sec,
                    event_type="overlap_or_spectral_shift_unknown", category="unknown_quarantine",
                    confidence=0.3,
                    details={
                        "clip_median_centroid_hz": round(c_med, 1),
                        "window_mean_centroid_hz": round(float(np.mean([frames[k]["spectral_centroid_hz"] for k in range(s_i, e_i)])), 1),
                        "note": "Could be sibilant burst, overlap, mic shift, or off-camera cue; speaker is UNKNOWN.",
                    },
                )
            )

    # --- 6. Balanced non-event control windows (no emphasis peak, no noise/overlap/VAD/off-camera anomaly) ---
    control_limit = int(ev_cfg.get("max_control_wav_per_source", 2))
    exclude_types = {
        "acoustic_emphasis_peak",
        "noise_or_high_floor_segment",
        "background_or_offcamera_energy_unknown",
        "overlap_or_spectral_shift_unknown",
        "possible_vad_split_or_clipped_edge",
    }
    busy_spans = [
        (max(0.0, e["start_sec"] - 0.15), min(duration_sec, e["end_sec"] + 0.15))
        for e in events
        if e["event_type"] in exclude_types
    ]
    calm_flags = [
        not any(bs <= f["t"] <= be for bs, be in busy_spans) and f["rms_z"] < 1.0
        for f in frames
    ]
    calm_runs = _runs(calm_flags, min_len=50)  # >= 0.50s non-event control window
    # Prefer distinct windows: try to include one speech-active non-emphasis window and one quiet window if present.
    candidates: list[tuple[int, int, str]] = []
    for s_i, e_i in calm_runs:
        sub_end = min(e_i - 1, s_i + 120)
        vad_ratio = float(np.mean([frames[k]["in_vad"] for k in range(s_i, sub_end + 1)]))
        kind = "steady_non_emphasis_speech" if vad_ratio >= 0.5 else "quiet_non_event_pause"
        candidates.append((s_i, sub_end, kind))

    chosen_ctrl: list[tuple[int, int, str]] = []
    for pref_kind in ("steady_non_emphasis_speech", "quiet_non_event_pause"):
        for cand in candidates:
            if cand[2] == pref_kind and cand not in chosen_ctrl and len(chosen_ctrl) < control_limit:
                chosen_ctrl.append(cand)
                break
    for cand in candidates:
        if len(chosen_ctrl) >= control_limit:
            break
        if cand not in chosen_ctrl:
            chosen_ctrl.append(cand)

    for s_i, sub_end, kind in sorted(chosen_ctrl, key=lambda x: x[0]):
        controls.append(
            _make_rec(
                source_id=source_id, event_id=next_id("CTRL"), fmap=fmap,
                start_sec=frames[s_i]["t"], end_sec=frames[sub_end]["t"] + hop_sec,
                event_type="non_event_control_window", category="control_negative",
                confidence=None,
                details={
                    "control_subtype": kind,
                    "note": "Balanced non-event review control window with no emphasis peak or noise/overlap/VAD anomaly.",
                },
            )
        )

    events.sort(key=lambda e: (e["start_sec"], e["end_sec"], e["event_id"]))
    cues.sort(key=lambda e: (e["start_sec"], e["end_sec"], e["event_id"]))
    return events, cues, controls
