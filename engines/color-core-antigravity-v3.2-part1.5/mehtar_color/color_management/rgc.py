"""Official ACES 1.3 Reference Gamut Compression (RGC) — Equations 1 to 6 & inverse 4b.

Reference: https://docs.acescentral.com/rgc/specification/
Official AMF Transform ID (ACES 1.3 / 2.0 docs):
    urn:ampas:aces:transformId:v2.0:Look.Academy.ReferenceGamutCompress.a2.v1
(Note: OCIO studio-config-v2.2.0_aces-v1.3_ocio-v2.4 labels its built-in Look with v1.5 ID.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from ..core.buffer import ColorBuffer, compute_pre_clamp_stats

ACES_RGC_OFFICIAL_TRANSFORM_ID = "urn:ampas:aces:transformId:v2.0:Look.Academy.ReferenceGamutCompress.a2.v1"

# Official ACES 1.3 static RGC constants (MUST remain separated from artistic parameters!)
ACES_RGC_OFFICIAL_THRESHOLD = np.array([0.815, 0.803, 0.880], dtype=np.float64)
ACES_RGC_OFFICIAL_LIMIT = np.array([1.147, 1.264, 1.312], dtype=np.float64)
ACES_RGC_OFFICIAL_POWER = 1.2

# Chromaticity coordinates per SMPTE S 2065-1 (AP0) and Academy S-2014-004 (AP1)
_AP0_PRIMARIES = np.array([[0.7347, 0.2653], [0.0000, 1.0000], [0.0001, -0.0770]], dtype=np.float64)
_AP1_PRIMARIES = np.array([[0.7130, 0.2930], [0.1650, 0.8300], [0.1280, 0.0440]], dtype=np.float64)
_ACES_WHITE_XY = np.array([0.32168, 0.33767], dtype=np.float64)


def _normalized_primary_matrix(primaries_xy: np.ndarray, white_xy: np.ndarray) -> np.ndarray:
    """Derive 3x3 Normalized Primary Matrix (NPM) per SMPTE RP 177:1993 Section 3.3."""
    p = np.column_stack([primaries_xy, 1.0 - primaries_xy[:, 0] - primaries_xy[:, 1]]).T
    w = np.array([white_xy[0] / white_xy[1], 1.0, (1.0 - white_xy[0] - white_xy[1]) / white_xy[1]], dtype=np.float64)
    c = np.linalg.solve(p, w)
    return p * c[np.newaxis, :]


NPM_AP0 = _normalized_primary_matrix(_AP0_PRIMARIES, _ACES_WHITE_XY)
NPM_AP1 = _normalized_primary_matrix(_AP1_PRIMARIES, _ACES_WHITE_XY)

# Equation 1 & Equation 6 matrices derived analytically via SMPTE RP 177:1993
T_RA1_AP0_TO_AP1 = np.linalg.inv(NPM_AP1) @ NPM_AP0
T_RA2_AP1_TO_AP0 = np.linalg.inv(NPM_AP0) @ NPM_AP1


@dataclass(frozen=True)
class RGCParams:
    """Parameters for RGC; official standard constants are constructed via official()."""

    threshold: tuple[float, float, float]
    limit: tuple[float, float, float]
    power: float
    is_official_standard: bool
    mode_label: str

    @classmethod
    def official(cls) -> "RGCParams":
        return cls(
            threshold=(0.815, 0.803, 0.880),
            limit=(1.147, 1.264, 1.312),
            power=1.2,
            is_official_standard=True,
            mode_label="aces_1_3_reference",
        )

    @classmethod
    def parametric_creative(
        cls,
        threshold: tuple[float, float, float],
        limit: tuple[float, float, float],
        power: float,
    ) -> "RGCParams":
        """Explicitly non-standard artistic variant (NOT AMF-trackable as reference RGC)."""
        if any(t <= 0.0 or t >= 1.0 for t in threshold):
            raise ValueError(f"threshold components must lie in (0, 1), got {threshold}")
        if any(lv <= tv or lv <= 1.0 for tv, lv in zip(threshold, limit)):
            raise ValueError(f"limit components must satisfy limit > max(1.0, threshold), got limit={limit}, threshold={threshold}")
        if power <= 0.0:
            raise ValueError(f"power must be > 0, got {power}")
        return cls(
            threshold=threshold,
            limit=limit,
            power=power,
            is_official_standard=False,
            mode_label="parametric_creative_non_standard",
        )

    def scale_s(self) -> np.ndarray:
        """Official scale term s from Equation 4:
        s = (l - t) / (((1 - t) / (l - t)) ** (-p) - 1) ** (1 / p)
        """
        t = np.asarray(self.threshold, dtype=np.float64)
        l = np.asarray(self.limit, dtype=np.float64)
        p = float(self.power)
        return (l - t) / np.power(np.power((1.0 - t) / (l - t), -p) - 1.0, 1.0 / p)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_label": self.mode_label,
            "is_official_standard": self.is_official_standard,
            "transform_id": ACES_RGC_OFFICIAL_TRANSFORM_ID if self.is_official_standard else None,
            "threshold": list(self.threshold),
            "limit": list(self.limit),
            "power": self.power,
            "scale_s": self.scale_s().tolist(),
        }


def rgc_compress_distance(d: np.ndarray, params: RGCParams = RGCParams.official()) -> np.ndarray:
    """Equation 4: compress normalized distance d -> dc (exact: d == l -> dc == 1.0).

    Note: Does NOT clamp negative RGB components globally; values with d > l produce dc > 1
    and remain slightly negative after compression, matching ACES 1.3 specification.
    """
    dn = np.asarray(d, dtype=np.float64)
    t = np.asarray(params.threshold, dtype=np.float64)
    p = float(params.power)
    s = params.scale_s()

    diff = np.maximum(dn - t, 0.0)
    dp = np.power(diff / s, p)
    compressed = t + diff / np.power(1.0 + dp, 1.0 / p)
    return np.where(dn < t, dn, compressed)


def rgc_decompress_distance(dc: np.ndarray, params: RGCParams = RGCParams.official()) -> np.ndarray:
    """Equation 4b: closed-form inverse of Equation 4 (valid for t <= dc < t + s)."""
    dn = np.asarray(dc, dtype=np.float64)
    t = np.asarray(params.threshold, dtype=np.float64)
    p = float(params.power)
    s = params.scale_s()

    in_band = (dn >= t) & (dn < t + s)
    safe_ratio = np.where(in_band, (dn - t) / s, 0.0)
    dp = np.power(np.maximum(safe_ratio, 0.0), p)
    inv_val = t + s * np.power(dp / np.maximum(1.0 - dp, 1e-15), 1.0 / p)
    return np.where(in_band, inv_val, dn)


def apply_rgc_acescg(
    acescg: np.ndarray,
    params: RGCParams = RGCParams.official(),
    *,
    inverse: bool = False,
    compute_stats: bool = True,
    use_sparse_fast: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run ACES 1.3 RGC Equations 2–5 directly on linear ACEScg (AP1) pixels.

    Optimization (v1.1.0): When use_sparse_fast=True, pixels/channels strictly inside the
    zone of trust (d < t) or A == 0 skip np.power completely and return exact unmodified values.
    Output is mathematically identical to full dense evaluation.
    """
    src = np.asarray(acescg)
    if src.shape[-1] != 3:
        raise ValueError(f"Expected last dim 3, got {src.shape}")
    pre_stats = compute_pre_clamp_stats(src, clamped=False).to_dict() if compute_stats else None

    if not use_sparse_fast:
        rgb = np.asarray(src, dtype=np.float64)
        a = np.max(rgb, axis=-1, keepdims=True)
        abs_a = np.abs(a)
        nonzero = a != 0.0
        safe_abs_a = np.where(nonzero, abs_a, 1.0)
        d = np.where(nonzero, (a - rgb) / safe_abs_a, 0.0)
        dc = rgc_decompress_distance(d, params) if inverse else rgc_compress_distance(d, params)
        rgb_out = np.where(nonzero, a - dc * abs_a, rgb)
    else:
        out_dtype = src.dtype if src.dtype in (np.float32, np.float64) else np.float64
        rgb_out = np.array(src, dtype=out_dtype, copy=True)
        # Equation 2: A = max(R, G, B); fast pre-filter avoids 3-channel broadcast for trust-zone pixels
        a = np.max(src, axis=-1)
        mn = np.min(src, axis=-1)
        t_min = out_dtype.type(min(params.threshold))
        cand = (a != 0.0) & ((a - mn) >= t_min * np.abs(a))
        if np.any(cand):
            sub_c = np.asarray(src[cand], dtype=np.float64)
            sub_a = np.max(sub_c, axis=-1, keepdims=True)
            sub_abs_a = np.abs(sub_a)
            t64 = np.asarray(params.threshold, dtype=np.float64)
            need_ch = (sub_a - sub_c) >= t64 * sub_abs_a
            if np.any(need_ch):
                d_sub = (sub_a - sub_c) / sub_abs_a
                dc_sub = rgc_decompress_distance(d_sub, params) if inverse else rgc_compress_distance(d_sub, params)
                rgb_out[cand] = np.where(d_sub >= t64, sub_a - dc_sub * sub_abs_a, sub_c).astype(out_dtype)

    post_stats = compute_pre_clamp_stats(rgb_out, clamped=False).to_dict() if compute_stats else None
    return rgb_out, {
        "params": params.to_dict(),
        "inverse": inverse,
        "sparse_fast_path": use_sparse_fast,
        "pre_rgc_stats": pre_stats,
        "post_rgc_stats": post_stats,
        "negative_values_note": (
            "Removing all negative values is NOT a requirement of ACES 1.3 RGC; "
            "values with normalized distance d > l retain dc > 1.0 (negative components)."
        ),
    }


def apply_rgc_aces2065(
    aces_ap0: np.ndarray,
    params: RGCParams = RGCParams.official(),
    *,
    inverse: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run full ACES 1.3 RGC Equations 1–6 on ACES2065-1 (AP0) pixels."""
    ap0 = np.asarray(aces_ap0, dtype=np.float64)
    ap1 = ap0 @ T_RA1_AP0_TO_AP1.T
    ap1_c, info = apply_rgc_acescg(ap1, params=params, inverse=inverse)
    ap0_c = ap1_c @ T_RA2_AP1_TO_AP0.T
    info["matrix_T_RA1_source"] = "SMPTE RP 177:1993 derived from AP0 & AP1 chromaticities"
    return ap0_c, info


def apply_rgc_to_buffer(
    buf: ColorBuffer,
    params: RGCParams = RGCParams.official(),
    *,
    compute_stats: bool = True,
) -> ColorBuffer:
    """Apply ACES 1.3 RGC to a scene-linear ACES2065-1 or ACEScg ColorBuffer (double-RGC guarded)."""
    buf.assert_not_double_rgc()
    buf.assert_scene_linear("apply_rgc_to_buffer")
    if buf.primaries == "AP1" or "acescg" in buf.color_space.lower():
        out, info = apply_rgc_acescg(buf.data, params=params, compute_stats=compute_stats)
    elif buf.primaries == "AP0" or "aces2065" in buf.color_space.lower():
        out, info = apply_rgc_aces2065(buf.data, params=params)
    else:
        raise ValueError(
            f"RGC requires ACES2065-1 (AP0) or ACEScg (AP1), got {buf.color_space} ({buf.primaries})."
        )
    from dataclasses import replace

    new_flags = replace(buf.flags, rgc_applied=True, rgc_mode=params.mode_label)
    arr_out = out if out.dtype == np.float32 else out.astype(np.float32)
    return buf.derive(
        data=arr_out,
        op_name="aces_1_3_rgc",
        parameters=info,
        flags=new_flags,
        notes=[
            "Official ACES 1.3 static RGC applied" if params.is_official_standard else "Non-standard parametric creative RGC applied",
            info["negative_values_note"],
        ],
        copy_data=False,
        compute_stats=compute_stats,
    )
