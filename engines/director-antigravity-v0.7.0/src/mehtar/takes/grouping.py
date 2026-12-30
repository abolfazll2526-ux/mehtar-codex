"""Take unit extraction, timebase validation, and RapidFuzz equivalence clustering.

Strictly preserves complementary unique beats and flags ambiguous equivalences or
critical-fact conflicts as `UNKNOWN` rather than merging them silently.
"""

from __future__ import annotations

from typing import Any

from rapidfuzz import fuzz

from .text_norm import (
    detect_critical_fact_mismatch,
    extract_critical_facts,
    normalize_persian_for_match,
)


def validate_segment_timebase(seg: dict[str, Any], expected_fps: str | None = None) -> list[str]:
    """Return list of integrity errors if timestamps/frames/PTS are inconsistent."""
    errs: list[str] = []
    s = seg.get("start_sec")
    e = seg.get("end_sec")
    sf = seg.get("start_frame")
    ef = seg.get("end_frame_exclusive")
    sp = seg.get("start_pts")
    ep = seg.get("end_pts")
    if s is None or e is None or float(s) < 0.0 or float(e) <= float(s):
        errs.append(f"invalid_sec_span:{s}->{e}")
    if sf is None or ef is None or int(sf) < 0 or int(ef) <= int(sf):
        errs.append(f"invalid_frame_span:{sf}->{ef}")
    if sp is not None and ep is not None and (int(sp) < 0 or int(ep) < int(sp)):
        errs.append(f"invalid_pts_span:{sp}->{ep}")
    if expected_fps and seg.get("fps_rational") and seg.get("fps_rational") != expected_fps:
        errs.append(f"fps_mismatch:{seg.get('fps_rational')}!={expected_fps}")
    return errs


def _is_crew_cue(seg: dict[str, Any], countdowns: list[dict[str, Any]], cfg_grp: dict[str, Any]) -> tuple[bool, str | None]:
    sid = seg["source_id"]
    s, e = float(seg["start_sec"]), float(seg["end_sec"])
    for cd in countdowns:
        if cd.get("source_id") != sid:
            continue
        cs, ce = float(cd["target_start_sec"]), float(cd["target_end_sec"])
        # Overlap check with countdown audit interval.
        if min(e, ce) > max(s, cs):
            return True, f"countdown_audit:{cd.get('audit_id')}"
    norm = normalize_persian_for_match(seg.get("text_raw", ""), apply_asr_phonetic_hints=True)
    for kw in cfg_grp.get("crew_cue_keywords", []):
        kw_n = normalize_persian_for_match(kw, apply_asr_phonetic_hints=True)
        if kw_n and kw_n in norm:
            return True, f"crew_keyword:{kw}"
    if seg.get("event_type") in {"countdown_cue", "crew_cue"}:
        return True, f"event_type:{seg.get('event_type')}"
    return False, None


def _is_suspicious_tail(seg: dict[str, Any], suspicious_tokens: list[dict[str, Any]]) -> tuple[bool, str | None]:
    sid = seg["source_id"]
    s, e = float(seg["start_sec"]), float(seg["end_sec"])
    for st in suspicious_tokens:
        if st.get("source_id") != sid:
            continue
        ts, te = float(st["start_sec"]), float(st["end_sec"])
        if min(e, te) > max(s, ts) and len(normalize_persian_for_match(seg.get("text_raw", "")).split()) <= 2:
            return True, f"suspicious_token:{st.get('flag_id')}"
    return False, None


def _pair_similarity(txt_a: str, txt_b: str) -> dict[str, float]:
    na = normalize_persian_for_match(txt_a, apply_asr_phonetic_hints=True)
    nb = normalize_persian_for_match(txt_b, apply_asr_phonetic_hints=True)
    if not na or not nb:
        return {"token_set": 0.0, "partial": 0.0, "ratio": 0.0, "ordered_seq": 0.0}
    toks_a = na.split()
    toks_b = nb.split()
    # Ordered token LCS ratio guards against pure bag-of-words false matches.
    m, n = len(toks_a), len(toks_b)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            cur = dp[j]
            if toks_a[i - 1] == toks_b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    lcs_ratio = round(100.0 * dp[n] / max(1, min(m, n)), 2)
    return {
        "token_set": round(float(fuzz.token_set_ratio(na, nb)), 2),
        "partial": round(float(fuzz.partial_ratio(na, nb)), 2),
        "ratio": round(float(fuzz.ratio(na, nb)), 2),
        "ordered_seq": lcs_ratio,
    }


def _merge_subsegments(segs: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge continuous same-utterance sub-segments across a tiny pause while preserving provenance."""
    first, last = segs[0], segs[-1]
    raw_joined = " ".join((s.get("text_raw") or "").strip() for s in segs if (s.get("text_raw") or "").strip())
    disp_joined = " ".join((s.get("text_display") or s.get("text_raw") or "").strip() for s in segs)
    confs = [float(s["confidence"]) for s in segs if s.get("confidence") is not None]
    return {
        "segment_ids": [s["segment_id"] for s in segs],
        "source_id": first["source_id"],
        "start_sec": float(first["start_sec"]),
        "end_sec": float(last["end_sec"]),
        "start_sec_rational": first.get("start_sec_rational"),
        "end_sec_rational": last.get("end_sec_rational"),
        "start_pts": int(first["start_pts"]) if first.get("start_pts") is not None else None,
        "end_pts": int(last["end_pts"]) if last.get("end_pts") is not None else None,
        "time_base": first.get("time_base"),
        "fps_rational": first.get("fps_rational"),
        "start_frame": int(first["start_frame"]),
        "end_frame_exclusive": int(last["end_frame_exclusive"]),
        "text_raw": raw_joined,
        "text_display": disp_joined,
        "asr_mean_confidence": round(sum(confs) / len(confs), 4) if confs else None,
        "speaker_label": "UNKNOWN",
        "merged_pause_gaps_sec": [
            round(float(segs[i + 1]["start_sec"]) - float(segs[i]["end_sec"]), 3)
            for i in range(len(segs) - 1)
        ],
    }


def _match_reference_beat(text_raw: str, ref_beats: list[dict[str, Any]]) -> dict[str, Any]:
    if not ref_beats:
        return {"beat_id": None, "role": "unknown", "match_status": "NOT_ASSESSED", "keyword_coverage": None, "fuzzy_score": None}
    norm = normalize_persian_for_match(text_raw, apply_asr_phonetic_hints=True)
    best: dict[str, Any] | None = None
    for b in ref_beats:
        ref_n = normalize_persian_for_match(b.get("reference_text_fa", ""), apply_asr_phonetic_hints=True)
        kws = [normalize_persian_for_match(k, apply_asr_phonetic_hints=True) for k in b.get("required_keywords", [])]
        hits = [k for k in kws if k and k in norm]
        kw_cov = round(len(hits) / max(1, len(kws)), 3) if kws else None
        p_score = float(fuzz.partial_ratio(ref_n, norm)) if ref_n and norm else 0.0
        # Require meaningful keyword overlap AND partial fuzzy match so unrelated beats stay NOT_ASSESSED.
        score = (0.6 * (kw_cov or 0.0) * 100.0) + (0.4 * p_score)
        if best is None or score > best["_score"]:
            best = {
                "_score": score,
                "beat_id": b["beat_id"],
                "role": b.get("role", "body"),
                "expected_position": b.get("expected_position"),
                "keyword_coverage": kw_cov,
                "matched_keywords": hits,
                "fuzzy_score": round(p_score, 2),
                "brief_notes": b.get("brief_notes"),
            }
    if best and (best["keyword_coverage"] or 0.0) >= 0.50 and best["fuzzy_score"] >= 62.0:
        best.pop("_score", None)
        best["match_status"] = "MATCHED_BRIEF_BEAT"
        return best
    return {
        "beat_id": None,
        "role": "body",
        "expected_position": None,
        "match_status": "NOT_ASSESSED",
        "keyword_coverage": None,
        "matched_keywords": [],
        "fuzzy_score": round(best["fuzzy_score"], 2) if best else None,
        "note": "No matching beat in creative brief section 3; NOT_ASSESSED (never scored 0).",
    }


def build_take_groups(
    *,
    segments: list[dict[str, Any]],
    countdowns: list[dict[str, Any]],
    suspicious_tokens: list[dict[str, Any]],
    disagreements: list[dict[str, Any]],
    ref_beats: list[dict[str, Any]],
    brand_terms: list[str],
    expected_fps_by_source: dict[str, str],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (take_groups, non_take_items, timebase_errors)."""
    gcfg = cfg["grouping"]
    merge_gap = float(gcfg.get("merge_adjacent_gap_sec", 0.35))
    echo_gap = float(gcfg.get("correction_echo_max_gap_sec", 0.45))
    echo_max_toks = int(gcfg.get("correction_echo_max_tokens", 5))
    ts_min = float(gcfg.get("cluster_token_set_min", 58.0))
    pt_min = float(gcfg.get("cluster_partial_min", 72.0))
    inc_ratio_max = float(gcfg.get("incomplete_length_ratio_max", 0.62))
    inc_endings = {normalize_persian_for_match(x) for x in gcfg.get("incomplete_ending_tokens", [])}

    timebase_errors: list[dict[str, Any]] = []
    non_take_items: list[dict[str, Any]] = []
    by_source: dict[str, list[dict[str, Any]]] = {}

    for seg in sorted(segments, key=lambda s: (s["source_id"], float(s["start_sec"]))):
        sid = seg["source_id"]
        tb_errs = validate_segment_timebase(seg, expected_fps=expected_fps_by_source.get(sid))
        if tb_errs:
            timebase_errors.append({"segment_id": seg.get("segment_id"), "source_id": sid, "errors": tb_errs})
            continue
        is_crew, crew_reason = _is_crew_cue(seg, countdowns, gcfg)
        if is_crew:
            non_take_items.append(
                {
                    "item_id": seg["segment_id"],
                    "source_id": sid,
                    "classification": "NON_TAKE_CREW_CUE",
                    "reason": crew_reason,
                    "start_sec": float(seg["start_sec"]),
                    "end_sec": float(seg["end_sec"]),
                    "start_frame": int(seg["start_frame"]),
                    "end_frame_exclusive": int(seg["end_frame_exclusive"]),
                    "text_raw": seg.get("text_raw", ""),
                    "speaker_label": "UNKNOWN",
                }
            )
            continue
        is_susp, susp_reason = _is_suspicious_tail(seg, suspicious_tokens)
        if is_susp:
            non_take_items.append(
                {
                    "item_id": seg["segment_id"],
                    "source_id": sid,
                    "classification": "SUSPICIOUS_TAIL_FRAGMENT",
                    "reason": susp_reason,
                    "start_sec": float(seg["start_sec"]),
                    "end_sec": float(seg["end_sec"]),
                    "start_frame": int(seg["start_frame"]),
                    "end_frame_exclusive": int(seg["end_frame_exclusive"]),
                    "text_raw": seg.get("text_raw", ""),
                    "speaker_label": "UNKNOWN",
                }
            )
            continue
        by_source.setdefault(sid, []).append(seg)

    # Step 1: Build candidate take units per source (bridging short intra-utterance pauses, isolating self-correction echoes).
    units: list[dict[str, Any]] = []
    uid_seq = 0
    for sid, segs in sorted(by_source.items()):
        i = 0
        while i < len(segs):
            buf = [segs[i]]
            # Check if next segment is a tiny-gap continuation vs short echo correction!
            while i + 1 < len(segs):
                cur = buf[-1]
                nxt = segs[i + 1]
                gap = float(nxt["start_sec"]) - float(cur["end_sec"])
                nxt_toks = normalize_persian_for_match(nxt.get("text_raw", ""), apply_asr_phonetic_hints=True).split()
                cur_toks = normalize_persian_for_match(cur.get("text_raw", ""), apply_asr_phonetic_hints=True).split()
                if gap <= echo_gap and len(nxt_toks) <= echo_max_toks and len(cur_toks) >= 6:
                    sim_echo = _pair_similarity(cur.get("text_raw", ""), nxt.get("text_raw", ""))
                    if sim_echo["token_set"] >= 65.0 or sim_echo["partial"] >= 75.0:
                        # Emit current utterance first, then emit nxt as a WORD_CORRECTION echo unit!
                        uid_seq += 1
                        merged = _merge_subsegments(buf)
                        merged["take_id"] = f"TAKE_{sid}_{uid_seq:02d}"
                        merged["prelim_role"] = "UTTERANCE"
                        units.append(merged)
                        uid_seq += 1
                        echo_u = _merge_subsegments([nxt])
                        echo_u["take_id"] = f"TAKE_{sid}_{uid_seq:02d}"
                        echo_u["prelim_role"] = "WORD_CORRECTION"
                        echo_u["correction_of_take_id"] = merged["take_id"]
                        units.append(echo_u)
                        buf = []
                        i += 2
                        break
                if gap <= merge_gap:
                    # Do not merge two separate full retakes that share high opening overlap!
                    sim_dup = _pair_similarity(cur.get("text_raw", ""), nxt.get("text_raw", ""))
                    if len(cur_toks) >= 4 and len(nxt_toks) >= 4 and sim_dup["token_set"] >= 65.0:
                        break
                    buf.append(nxt)
                    i += 1
                else:
                    break
            if buf:
                uid_seq += 1
                merged = _merge_subsegments(buf)
                merged["take_id"] = f"TAKE_{sid}_{uid_seq:02d}"
                merged["prelim_role"] = "UTTERANCE"
                units.append(merged)
                i += 1

    # Enrich each unit with critical facts, overlapping disagreements, and brief beat match.
    for u in units:
        sid = u["source_id"]
        u["critical_facts"] = extract_critical_facts(u["text_raw"], brand_terms=brand_terms)
        u["reference_beat"] = _match_reference_beat(u["text_raw"], ref_beats)
        u["norm_token_count"] = len(normalize_persian_for_match(u["text_raw"], apply_asr_phonetic_hints=True).split())
        ov_diffs = [
            d for d in disagreements
            if d.get("source_id") == sid and min(u["end_sec"], float(d["end_sec"])) > max(u["start_sec"], float(d["start_sec"]))
        ]
        u["overlapping_disagreements"] = [d["disagreement_id"] for d in ov_diffs]
        u["disagreement_count"] = len(ov_diffs)
        # Attach suspicious tail warning if one lies within 1.2s after this take in same source.
        u["nearby_suspicious_tails"] = [
            nt["item_id"] for nt in non_take_items
            if nt["source_id"] == sid
            and nt["classification"] == "SUSPICIOUS_TAIL_FRAGMENT"
            and 0.0 <= nt["start_sec"] - u["end_sec"] <= 1.2
        ]

    # Step 2: Connected-component clustering with RapidFuzz + ordered similarity.
    n = len(units)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pair_records: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            ui, uj = units[i], units[j]
            sim = _pair_similarity(ui["text_raw"], uj["text_raw"])
            fact_mm = detect_critical_fact_mismatch(ui["critical_facts"], uj["critical_facts"])
            same_correction = (
                ui.get("correction_of_take_id") == uj["take_id"]
                or uj.get("correction_of_take_id") == ui["take_id"]
            )
            linked = same_correction or (sim["token_set"] >= ts_min and sim["partial"] >= pt_min)
            if linked:
                union(i, j)
                pair_records.append(
                    {
                        "take_a": ui["take_id"],
                        "take_b": uj["take_id"],
                        "similarity": sim,
                        "critical_fact_mismatches": fact_mm,
                        "equivalence_status": "UNKNOWN_FACT_CONFLICT" if fact_mm else ("LINKED_CORRECTION" if same_correction else "CANDIDATE_COMPARABLE"),
                    }
                )

    clusters: dict[int, list[dict[str, Any]]] = {}
    for idx, u in enumerate(units):
        clusters.setdefault(find(idx), []).append(u)

    # Step 3: Assign explicit take categories inside each group.
    groups: list[dict[str, Any]] = []
    gid_seq = 0
    for members in sorted(clusters.values(), key=lambda ms: (min(m["source_id"] for m in ms), min(m["start_sec"] for m in ms))):
        gid_seq += 1
        max_len = max(m["norm_token_count"] for m in members)
        distinct_sources = sorted({m["source_id"] for m in members})
        has_fact_conflict = False
        m_ids = {m["take_id"] for m in members}
        rel_pairs = [p for p in pair_records if p["take_a"] in m_ids and p["take_b"] in m_ids]
        for p in rel_pairs:
            if p["critical_fact_mismatches"]:
                has_fact_conflict = True

        # Find representative role & beat ID if any member matched brief.
        matched_beats = [m["reference_beat"] for m in members if m["reference_beat"]["match_status"] == "MATCHED_BRIEF_BEAT"]
        group_beat = matched_beats[0] if matched_beats else {"beat_id": None, "role": "body", "match_status": "NOT_ASSESSED"}
        group_id = f"GRP_{group_beat['beat_id']}_{gid_seq:02d}" if group_beat.get("beat_id") else f"GRP_BEAT_{gid_seq:02d}"

        if len(members) == 1:
            m = members[0]
            end_toks = normalize_persian_for_match(m["text_raw"]).split()
            ends_hanging = bool(end_toks and end_toks[-1] in inc_endings)
            if ends_hanging:
                m["take_category"] = "INCOMPLETE_TAKE"
                group_type = "SINGLE_INCOMPLETE_TAKE"
            else:
                m["take_category"] = "COMPLEMENTARY_DIALOGUE"
                group_type = "COMPLEMENTARY_UNIQUE_BEAT"
            m["group_equivalence_status"] = "UNIQUE_NOT_DUPLICATE"
        else:
            group_type = "UNKNOWN_EQUIVALENCE_CONFLICT" if has_fact_conflict else "MULTI_TAKE_CLUSTER"
            seen_complete_sources: set[str] = set()
            members_sorted = sorted(members, key=lambda x: (x["source_id"], x["start_sec"]))
            for m in members_sorted:
                toks = normalize_persian_for_match(m["text_raw"]).split()
                ends_hanging = bool(toks and toks[-1] in inc_endings)
                len_ratio = m["norm_token_count"] / max(1, max_len)
                if m["prelim_role"] == "WORD_CORRECTION":
                    m["take_category"] = "WORD_CORRECTION"
                    m["group_equivalence_status"] = "PARTIAL_CORRECTION_FRAGMENT"
                elif ends_hanging or len_ratio < inc_ratio_max:
                    m["take_category"] = "RESTART" if ends_hanging and m["norm_token_count"] <= 5 else "INCOMPLETE_TAKE"
                    m["group_equivalence_status"] = "INCOMPLETE_NOT_EQUIVALENT"
                elif has_fact_conflict:
                    m["take_category"] = "UNKNOWN"
                    m["group_equivalence_status"] = "UNKNOWN_CRITICAL_FACT_CONFLICT"
                elif m["source_id"] in seen_complete_sources:
                    m["take_category"] = "RETAKE_REPEAT"
                    m["group_equivalence_status"] = "CANDIDATE_COMPARABLE"
                elif len(seen_complete_sources) >= 1 and m["source_id"] not in seen_complete_sources:
                    m["take_category"] = "ALTERNATE_COVERAGE"
                    m["group_equivalence_status"] = "CANDIDATE_COMPARABLE"
                else:
                    m["take_category"] = "COMPLETE_TAKE"
                    m["group_equivalence_status"] = "CANDIDATE_COMPARABLE"
                    seen_complete_sources.add(m["source_id"])

                # Second pass: keep ALL complete multi-source candidates comparable cleanly.
                if m["take_category"] == "ALTERNATE_COVERAGE":
                    seen_complete_sources.add(m["source_id"])

        groups.append(
            {
                "group_id": group_id,
                "group_type": group_type,
                "reference_beat": group_beat,
                "distinct_sources": distinct_sources,
                "take_count": len(members),
                "has_critical_fact_conflict": has_fact_conflict,
                "is_complementary_unique": len(members) == 1 and members[0]["take_category"] == "COMPLEMENTARY_DIALOGUE",
                "pairwise_links": rel_pairs,
                "takes": sorted(members, key=lambda x: (x["source_id"], x["start_sec"])),
            }
        )

    return groups, non_take_items, timebase_errors
