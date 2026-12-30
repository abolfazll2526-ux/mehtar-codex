"""Reference transfer functions (S-Log3, BT.709, BT.1886, sRGB, HLG) with strict domain guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

from ..core.exceptions import InvalidColorSpaceStateError

# Official Sony S-Log3 reference points (Technical Summary for S-Gamut3.Cine/S-Log3)
# 10-bit Full (Extended) range codes: black=95 (0.0), 18% gray=420 (0.18), 90% white=598 (~0.90)
SLOG3_CUT_LINEAR = 0.01125000
SLOG3_CUT_CODE_10 = 171.2102946929
SLOG3_REFERENCE_CODES_10BIT: tuple[tuple[int, float, str], ...] = (
    (95, 0.0, "0% black (Sony ref code 95)"),
    (420, 0.18, "18% middle gray (Sony ref code 420)"),
    (598, 0.900839670409, "90% white (Sony ref code 598 -> ~0.90)"),
)


def slog3_encode(
    scene_linear: np.ndarray | float,
    *,
    output_domain: Literal["normalized_0_1", "code_10bit", "code_12bit"] = "normalized_0_1",
) -> np.ndarray:
    """Sony S-Log3 OETF from scene-referred linear reflectance."""
    x = np.asarray(scene_linear, dtype=np.float64)
    high = (420.0 + np.log10(np.maximum((x + 0.01) / (0.18 + 0.01), 1e-12)) * 261.5) / 1023.0
    low = (x * (SLOG3_CUT_CODE_10 - 95.0) / SLOG3_CUT_LINEAR + 95.0) / 1023.0
    y = np.where(x >= SLOG3_CUT_LINEAR, high, low)
    if output_domain == "normalized_0_1":
        return y
    if output_domain == "code_10bit":
        return y * 1023.0
    if output_domain == "code_12bit":
        return y * 4095.0
    raise ValueError(f"Unsupported output_domain: {output_domain}")


def slog3_decode(
    signal: np.ndarray | float,
    *,
    input_domain: Literal["normalized_0_1", "code_10bit", "code_12bit"] = "normalized_0_1",
) -> np.ndarray:
    """Sony S-Log3 inverse transfer function with explicit domain guard against double-normalization.

    IMPORTANT (Sony specification): S-Log3 is recorded in Full (Extended) range [0..1023] in XAVC/SDI.
    Code 95 maps to reflectance 0.0. Passing full-range code 95 through a limited-range remap
    (95 - 64) / 876 * 1023 ≈ 36.2 is a critical bug and is strictly avoided here.
    """
    arr = np.asarray(signal, dtype=np.float64)
    if input_domain == "normalized_0_1":
        # Guard: catch obvious accidental un-normalized 10-bit codes passed as [0, 1]
        if np.any(np.abs(arr) > 4.0):
            raise InvalidColorSpaceStateError(
                "S-Log3 decode received values > 4.0 with input_domain='normalized_0_1'. "
                "Specify input_domain='code_10bit' (or 'code_12bit') to avoid scaling errors."
            )
        y = arr
    elif input_domain == "code_10bit":
        y = arr / 1023.0
    elif input_domain == "code_12bit":
        y = arr / 4095.0
    else:
        raise ValueError(f"Unsupported input_domain: {input_domain}")

    cut = SLOG3_CUT_CODE_10 / 1023.0
    high = np.power(10.0, (y * 1023.0 - 420.0) / 261.5) * (0.18 + 0.01) - 0.01
    low = (y * 1023.0 - 95.0) * SLOG3_CUT_LINEAR / (SLOG3_CUT_CODE_10 - 95.0)
    return np.where(y >= cut, high, low)


def bt709_oetf(linear: np.ndarray | float) -> np.ndarray:
    """ITU-R BT.709 OETF (preserves negative/super-white sign safely when needed)."""
    l = np.asarray(linear, dtype=np.float64)
    a = np.abs(l)
    encoded = np.where(a < 0.018, 4.5 * a, 1.099 * np.power(np.maximum(a, 1e-12), 0.45) - 0.099)
    return np.copysign(encoded, l)


def bt709_inverse_oetf(signal: np.ndarray | float) -> np.ndarray:
    """Inverse ITU-R BT.709 OETF (reference curve, NOT display BT.1886 EOTF)."""
    v = np.asarray(signal, dtype=np.float64)
    a = np.abs(v)
    decoded = np.where(a < 0.081, a / 4.5, np.power(np.maximum((a + 0.099) / 1.099, 0.0), 1.0 / 0.45))
    return np.copysign(decoded, v)


def srgb_oetf(linear: np.ndarray | float) -> np.ndarray:
    """IEC 61966-2-1 sRGB encoding function (for display-referred brand graphics / previews only)."""
    l = np.asarray(linear, dtype=np.float64)
    a = np.abs(l)
    enc = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(np.maximum(a, 1e-12), 1.0 / 2.4) - 0.055)
    return np.copysign(enc, l)


def srgb_eotf(signal: np.ndarray | float) -> np.ndarray:
    """IEC 61966-2-1 sRGB decoding function."""
    v = np.asarray(signal, dtype=np.float64)
    a = np.abs(v)
    dec = np.where(a <= 0.04045, a / 12.92, np.power(np.maximum((a + 0.055) / 1.055, 0.0), 2.4))
    return np.copysign(dec, v)


@dataclass(frozen=True)
class BT1886Params:
    """ITU-R BT.1886 EOTF parameters."""

    l_w: float = 100.0  # cd/m^2 display peak white
    l_b: float = 0.0    # cd/m^2 display black luminance (0.0 for ideal reference, e.g. 0.05 for LCD)
    gamma: float = 2.4

    def coefficients(self) -> tuple[float, float]:
        lw_g = self.l_w ** (1.0 / self.gamma)
        lb_g = self.l_b ** (1.0 / self.gamma)
        a = (lw_g - lb_g) ** self.gamma
        b = lb_g / max(lw_g - lb_g, 1e-15)
        return a, b


def bt1886_eotf(
    signal: np.ndarray | float,
    params: BT1886Params = BT1886Params(),
    *,
    normalize_to_0_1: bool = True,
    subtract_black_offset: bool = False,
) -> tuple[np.ndarray, bool]:
    """ITU-R BT.1886 EOTF.

    Returns (luminance_or_normalized, black_offset_normalized_flag).
    If normalize_to_0_1=True and subtract_black_offset=True, maps [L_b, L_w] -> [0, 1].
    If normalize_to_0_1=True and subtract_black_offset=False, divides absolute luminance by L_w
    so L_b/L_w remains visible (not normalized away!).
    """
    is_f32 = isinstance(signal, np.ndarray) and signal.dtype == np.float32
    v = signal if is_f32 else np.asarray(signal, dtype=np.float64)
    if params.l_b == 0.0 and normalize_to_0_1:
        # Exact mathematical simplification when L_b == 0.0: (L_w * v^gamma) / L_w == v^gamma
        out = np.power(np.maximum(v, 0.0), np.float32(params.gamma) if is_f32 else params.gamma)
        return out, False
    a, b = params.coefficients()
    if is_f32:
        lum = np.float32(a) * np.power(np.maximum(v + np.float32(b), np.float32(0.0)), np.float32(params.gamma))
        if not normalize_to_0_1:
            return lum, False
        if subtract_black_offset:
            denom = np.float32(max(params.l_w - params.l_b, 1e-15))
            return (lum - np.float32(params.l_b)) / denom, True
        return lum / np.float32(max(params.l_w, 1e-15)), False
    lum = a * np.power(np.maximum(v + b, 0.0), params.gamma)
    if not normalize_to_0_1:
        return lum, False
    if subtract_black_offset:
        denom = max(params.l_w - params.l_b, 1e-15)
        return (lum - params.l_b) / denom, True
    return lum / max(params.l_w, 1e-15), False


def bt1886_inverse_eotf(
    linear_val: np.ndarray | float,
    params: BT1886Params = BT1886Params(),
    *,
    input_is_normalized_0_1: bool = True,
    black_offset_normalized: bool = False,
) -> np.ndarray:
    """Inverse ITU-R BT.1886 EOTF."""
    x = np.asarray(linear_val, dtype=np.float64)
    if input_is_normalized_0_1:
        if black_offset_normalized:
            lum = x * (params.l_w - params.l_b) + params.l_b
        else:
            lum = x * params.l_w
    else:
        lum = x
    a, b = params.coefficients()
    return np.power(np.maximum(lum / max(a, 1e-15), 0.0), 1.0 / params.gamma) - b


def hlg_oetf(scene_linear: np.ndarray | float) -> np.ndarray:
    """ITU-R BT.2100 HLG OETF (scene-referred [0..1])."""
    e = np.maximum(np.asarray(scene_linear, dtype=np.float64), 0.0)
    a = 0.17883277
    b = 1.0 - 4.0 * a
    c = 0.5 - a * np.log(4.0 * a)
    return np.where(e <= 1.0 / 12.0, np.sqrt(3.0 * e), a * np.log(np.maximum(12.0 * e - b, 1e-12)) + c)


def hlg_inverse_oetf(signal: np.ndarray | float) -> np.ndarray:
    """ITU-R BT.2100 HLG inverse OETF."""
    ep = np.maximum(np.asarray(signal, dtype=np.float64), 0.0)
    a = 0.17883277
    b = 1.0 - 4.0 * a
    c = 0.5 - a * np.log(4.0 * a)
    return np.where(ep <= 0.5, (ep * ep) / 3.0, (np.exp((ep - c) / a) + b) / 12.0)
