"""Exact rational timebase, PTS, frame indexing, and VFR diagnostics.

All timestamps inside Mehtar are represented via exact rational fractions
(numerator/denominator) and integer stream PTS ticks alongside explicit
frame indices — never rounded floats as the source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence


def format_rational(value: Fraction) -> str:
    """Serialize a Fraction as an exact 'num/den' string."""
    return f"{value.numerator}/{value.denominator}"


def parse_rational(raw: str | int | float | Fraction | None) -> Fraction | None:
    """Parse FFmpeg/PyAV rational strings like '25/1', '30000/1001', or '0/0'."""
    if raw is None:
        return None
    if isinstance(raw, Fraction):
        return raw
    if isinstance(raw, int):
        return Fraction(raw, 1)
    if isinstance(raw, float):
        return Fraction(raw).limit_denominator(1_000_000)
    text = str(raw).strip()
    if not text or text.upper() in {"N/A", "NONE", "NULL"}:
        return None
    if "/" in text:
        num_s, den_s = text.split("/", 1)
        num = int(num_s.strip())
        den = int(den_s.strip())
        if den == 0:
            return None
        return Fraction(num, den)
    return Fraction(text)


def fraction_to_float(value: Fraction | None) -> float | None:
    if value is None:
        return None
    return float(value)


def format_timecode_ms(seconds: Fraction) -> str:
    """Format rational seconds into mm:ss.mmm for human-readable reports only."""
    total_ms = round(float(seconds) * 1000)
    sign = "-" if total_ms < 0 else ""
    total_ms = abs(total_ms)
    minutes, rem_ms = divmod(total_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{sign}{minutes:02d}:{secs:02d}.{ms:03d}"


@dataclass(frozen=True)
class FrameTiming:
    frame_index: int
    pts: int | None
    dts: int | None
    duration_ticks: int | None
    time_base: Fraction
    pts_time: Fraction | None
    duration_sec: Fraction | None
    is_keyframe: bool
    pict_type: str | None = None


@dataclass(frozen=True)
class VFRReport:
    is_vfr: bool
    frame_count: int
    r_frame_rate: Fraction | None
    avg_frame_rate: Fraction | None
    nominal_delta_ticks: int | None
    unique_delta_ticks: list[int]
    non_monotonic_pts_count: int
    duplicate_pts_count: int
    missing_pts_count: int
    max_delta_deviation_ms: float | None
    detection_method: str
    warnings: list[str]


def pts_to_seconds(pts: int, time_base: Fraction) -> Fraction:
    return Fraction(pts, 1) * time_base


def analyze_vfr(
    pts_values: Sequence[int | None],
    time_base: Fraction,
    r_frame_rate: Fraction | None = None,
    avg_frame_rate: Fraction | None = None,
    tolerance_ticks: int = 1,
) -> VFRReport:
    """Classify CFR vs VFR from decoded/demuxed frame PTS sequence.

    Uses actual inter-frame PTS deltas first; cross-checks r_frame_rate vs
    avg_frame_rate when available.
    """
    warnings: list[str] = []
    frame_count = len(pts_values)
    missing_pts = sum(1 for p in pts_values if p is None)
    if missing_pts:
        warnings.append(f"MISSING_PTS:{missing_pts}")

    valid_pts = [p for p in pts_values if p is not None]
    non_monotonic = 0
    duplicates = 0
    deltas: list[int] = []
    for prev, curr in zip(valid_pts, valid_pts[1:]):
        delta = curr - prev
        if delta < 0:
            non_monotonic += 1
        elif delta == 0:
            duplicates += 1
        else:
            deltas.append(delta)

    if non_monotonic:
        warnings.append(f"NON_MONOTONIC_PTS:{non_monotonic}")
    if duplicates:
        warnings.append(f"DUPLICATE_PTS:{duplicates}")

    unique_deltas = sorted(set(deltas))
    nominal_delta: int | None = None
    max_dev_ms: float | None = None
    is_vfr = False

    if deltas:
        # Mode of inter-frame deltas represents nominal tick step.
        counts: dict[int, int] = {}
        for d in deltas:
            counts[d] = counts.get(d, 0) + 1
        nominal_delta = max(counts.items(), key=lambda item: (item[1], -item[0]))[0]
        max_tick_dev = max(abs(d - nominal_delta) for d in deltas)
        max_dev_ms = float(Fraction(max_tick_dev, 1) * time_base * 1000)
        if max_tick_dev > tolerance_ticks:
            is_vfr = True
            warnings.append(f"VFR_DELTA_SPREAD_MS:{max_dev_ms:.3f}")

    # Cross-check header rates (tolerant of tiny rounding differences < 0.01 fps).
    if r_frame_rate is not None and avg_frame_rate is not None:
        if abs(float(r_frame_rate) - float(avg_frame_rate)) > 0.01:
            is_vfr = True
            warnings.append(
                f"RATE_MISMATCH:r={format_rational(r_frame_rate)},avg={format_rational(avg_frame_rate)}"
            )

    if non_monotonic > 0 or duplicates > 0:
        is_vfr = True

    return VFRReport(
        is_vfr=is_vfr,
        frame_count=frame_count,
        r_frame_rate=r_frame_rate,
        avg_frame_rate=avg_frame_rate,
        nominal_delta_ticks=nominal_delta,
        unique_delta_ticks=unique_deltas[:32],
        non_monotonic_pts_count=non_monotonic,
        duplicate_pts_count=duplicates,
        missing_pts_count=missing_pts,
        max_delta_deviation_ms=round(max_dev_ms, 6) if max_dev_ms is not None else None,
        detection_method="pts_deltas_and_header_rate_crosscheck",
        warnings=warnings,
    )


def map_time_to_frame(
    target_seconds: Fraction,
    frame_pts_seconds: Sequence[Fraction],
    mode: str = "nearest_le",
) -> int:
    """Map an exact rational timestamp to a frame index using actual PTS table.

    Never assumes constant frame duration (safe for VFR). Raises ValueError on
    empty PTS table, non-monotonic table, or out-of-range query.
    """
    if not frame_pts_seconds:
        raise ValueError("Cannot map timestamp: frame PTS table is empty.")

    for i in range(1, len(frame_pts_seconds)):
        if frame_pts_seconds[i] <= frame_pts_seconds[i - 1]:
            raise ValueError(
                f"Non-monotonic or duplicate PTS at frame {i}: "
                f"{frame_pts_seconds[i - 1]} -> {frame_pts_seconds[i]}"
            )

    first = frame_pts_seconds[0]
    last = frame_pts_seconds[-1]
    if target_seconds < first:
        raise ValueError(
            f"Timestamp {format_rational(target_seconds)} precedes first frame PTS {format_rational(first)}"
        )

    # Estimate upper bound conservatively only when querying strictly past last PTS.
    if len(frame_pts_seconds) >= 2:
        last_step = frame_pts_seconds[-1] - frame_pts_seconds[-2]
    else:
        last_step = Fraction(0, 1)
    if target_seconds > last + last_step:
        raise ValueError(
            f"Timestamp {format_rational(target_seconds)} exceeds stream end {format_rational(last + last_step)}"
        )

    if mode == "nearest_le":
        chosen = 0
        for idx, pts_s in enumerate(frame_pts_seconds):
            if pts_s <= target_seconds:
                chosen = idx
            else:
                break
        return chosen
    if mode == "nearest":
        return min(
            range(len(frame_pts_seconds)),
            key=lambda idx: abs(frame_pts_seconds[idx] - target_seconds),
        )
    raise ValueError(f"Unsupported mapping mode: {mode}")


def map_proxy_frame_to_source(
    proxy_frame_index: int,
    proxy_pts_seconds: Sequence[Fraction],
    source_pts_seconds: Sequence[Fraction],
    max_tolerance_sec: Fraction = Fraction(1, 1000),
) -> tuple[int, Fraction]:
    """Map a proxy frame back to the exact source frame via PTS equality/tolerance.

    Returns (source_frame_index, abs_delta_seconds). Raises ValueError if proxy
    and source drift beyond max_tolerance_sec.
    """
    if proxy_frame_index < 0 or proxy_frame_index >= len(proxy_pts_seconds):
        raise ValueError(
            f"Proxy frame index {proxy_frame_index} out of bounds [0, {len(proxy_pts_seconds)})"
        )
    if len(proxy_pts_seconds) != len(source_pts_seconds):
        raise ValueError(
            f"Frame count mismatch: proxy={len(proxy_pts_seconds)} vs source={len(source_pts_seconds)}"
        )
    target = proxy_pts_seconds[proxy_frame_index]
    source_pts = source_pts_seconds[proxy_frame_index]
    delta = abs(target - source_pts)
    if delta > max_tolerance_sec:
        raise ValueError(
            f"VFR/PTS mapping drift at frame {proxy_frame_index}: "
            f"proxy={float(target):.6f}s vs source={float(source_pts):.6f}s "
            f"(delta={float(delta)*1000:.3f}ms > {float(max_tolerance_sec)*1000:.3f}ms)"
        )
    return proxy_frame_index, delta


def assert_strict_frame_mapping(
    source_frames: Iterable[FrameTiming],
    proxy_frames: Iterable[FrameTiming],
    max_tolerance_ms: float = 1.0,
) -> dict:
    """Validate 1:1 PTS and frame-count equivalence between source and proxy."""
    src_list = list(source_frames)
    prx_list = list(proxy_frames)
    if not src_list or not prx_list:
        raise ValueError("Cannot validate frame mapping: empty frame list.")
    if len(src_list) != len(prx_list):
        raise ValueError(
            f"Frame count mismatch between source ({len(src_list)}) and proxy ({len(prx_list)})."
        )

    tol = Fraction(int(round(max_tolerance_ms * 1000)), 1_000_000)
    src_base_rel = [f.pts_time - src_list[0].pts_time for f in src_list if f.pts_time is not None]
    prx_base_rel = [f.pts_time - prx_list[0].pts_time for f in prx_list if f.pts_time is not None]
    if len(src_base_rel) != len(src_list) or len(prx_base_rel) != len(prx_list):
        raise ValueError("Missing PTS detected during source-to-proxy mapping validation.")

    max_err = Fraction(0, 1)
    worst_frame = 0
    for idx, (s_rel, p_rel) in enumerate(zip(src_base_rel, prx_base_rel)):
        err = abs(s_rel - p_rel)
        if err > max_err:
            max_err = err
            worst_frame = idx

    passed = max_err <= tol
    return {
        "passed": passed,
        "source_frame_count": len(src_list),
        "proxy_frame_count": len(prx_list),
        "max_abs_pts_error_sec": format_rational(max_err),
        "max_abs_pts_error_ms": round(float(max_err) * 1000.0, 6),
        "worst_frame_index": worst_frame,
        "tolerance_ms": max_tolerance_ms,
        "source_first_pts_sec": format_rational(src_list[0].pts_time) if src_list[0].pts_time is not None else None,
        "proxy_first_pts_sec": format_rational(prx_list[0].pts_time) if prx_list[0].pts_time is not None else None,
    }
