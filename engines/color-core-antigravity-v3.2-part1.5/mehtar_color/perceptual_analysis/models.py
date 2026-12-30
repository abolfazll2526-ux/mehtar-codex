"""Perceptual color models: DisplaySpec, BT.1886, OKLab/OKLCh, Linear->XYZ->CIELAB, CIEDE2000 (Chapter 2, Section 1)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any
import numpy as np

from ..color_management.curves import BT1886Params, bt1886_eotf
from ..core.buffer import (
    ColorBuffer,
    EncodingRange,
    SceneDisplayState,
)
from ..core.exceptions import DoubleTransformError

# ITU-R BT.709 primaries & D65 white point
_BT709_PRIMARIES = np.array([[0.6400, 0.3300], [0.3000, 0.6000], [0.1500, 0.0600]], dtype=np.float64)
_D65_WHITE_XY = np.array([0.3127, 0.3290], dtype=np.float64)


def _npm(primaries_xy: np.ndarray, white_xy: np.ndarray) -> np.ndarray:
    p = np.column_stack([primaries_xy, 1.0 - primaries_xy[:, 0] - primaries_xy[:, 1]]).T
    w = np.array([white_xy[0] / white_xy[1], 1.0, (1.0 - white_xy[0] - white_xy[1]) / white_xy[1]], dtype=np.float64)
    c = np.linalg.solve(p, w)
    return p * c[np.newaxis, :]


M_REC709_TO_XYZ_D65 = _npm(_BT709_PRIMARIES, _D65_WHITE_XY)
M_XYZ_D65_TO_REC709 = np.linalg.inv(M_REC709_TO_XYZ_D65)
D65_WHITE_XYZ = M_REC709_TO_XYZ_D65 @ np.ones(3, dtype=np.float64)  # exact match to matrix white

# Exact Björn Ottosson linear sRGB/Rec.709 <-> OKLab matrices (updated 2021-01-25)
# Source: https://bottosson.github.io/posts/oklab/
_M_LINRGB_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
_M_LMS_TO_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)
# Exact inverses of Ottosson's 2021-01-25 forward matrices (eliminates 1e-7 rounding drift
# present in the 10-decimal rounded inverse literals; max diff vs published literals < 1e-9).
_M_OKLAB_TO_LMS = np.linalg.inv(_M_LMS_TO_OKLAB)
_M_LMS_TO_LINRGB = np.linalg.inv(_M_LINRGB_TO_LMS)


@dataclass(frozen=True)
class DisplaySpec:
    """Explicit display specification required before perceptual/aesthetic analysis."""

    name: str = "BT.1886_Rec.709_D65_100nit"
    primaries: str = "BT.709"
    white_point_name: str = "D65"
    white_point_xy: tuple[float, float] = (0.3127, 0.3290)
    eotf_name: str = "BT.1886"
    l_w_nits: float = 100.0
    l_b_nits: float = 0.0
    gamma: float = 2.4
    subtract_black_offset: bool = False

    def bt1886_params(self) -> BT1886Params:
        return BT1886Params(l_w=self.l_w_nits, l_b=self.l_b_nits, gamma=self.gamma)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "primaries": self.primaries,
            "white_point_name": self.white_point_name,
            "white_point_xy": list(self.white_point_xy),
            "eotf_name": self.eotf_name,
            "l_w_nits": self.l_w_nits,
            "l_b_nits": self.l_b_nits,
            "gamma": self.gamma,
            "subtract_black_offset": self.subtract_black_offset,
        }


def display_buffer_to_linear_rec709(
    display_buf: ColorBuffer,
    display_spec: DisplaySpec = DisplaySpec(),
    *,
    compute_stats: bool = True,
) -> ColorBuffer:
    """Linearize a DISPLAY_REFERRED BT.1886 buffer for perceptual colorimetry.

    - Rejects raw SCENE_REFERRED buffers (analysis must run on DisplaySpec output!).
    - Blocks double-linearization explicitly.
    - Tracks black_offset_normalized in buffer flags.
    """
    display_buf.assert_display_referred("display_buffer_to_linear_rec709")
    if display_buf.flags.linearized or display_buf.transfer_function.lower() == "linear":
        raise DoubleTransformError(
            "Display buffer is already linearized; refusing to apply BT.1886 EOTF a second time."
        )
    if display_spec.eotf_name.upper() != "BT.1886":
        raise ValueError(f"Unsupported DisplaySpec EOTF: {display_spec.eotf_name}")

    lin, black_norm = bt1886_eotf(
        display_buf.data,
        display_spec.bt1886_params(),
        normalize_to_0_1=True,
        subtract_black_offset=display_spec.subtract_black_offset,
    )
    new_flags = replace(
        display_buf.flags,
        linearized=True,
        black_offset_normalized=black_norm,
    )
    out_arr = lin if lin.dtype == np.float32 else lin.astype(np.float32)
    return display_buf.derive(
        data=out_arr,
        op_name="display_bt1886_eotf_to_linear",
        parameters={
            "display_spec": display_spec.to_dict(),
            "black_offset_normalized": black_norm,
        },
        primaries="BT.709",
        transfer_function="linear",
        encoding_range=EncodingRange.DISPLAY_0_1,
        scene_display_state=SceneDisplayState.DISPLAY_REFERRED,
        flags=new_flags,
        notes=[
            "BT.1886 EOTF applied strictly once to DISPLAY_REFERRED buffer.",
            f"black_offset_normalized={black_norm} recorded explicitly.",
        ],
        copy_data=False,
        compute_stats=compute_stats,
    )


# Precomputed float32 matrices for fast perceptual hot paths
_M_LINRGB_TO_LMS_F32 = _M_LINRGB_TO_LMS.astype(np.float32)
_M_LMS_TO_OKLAB_F32 = _M_LMS_TO_OKLAB.astype(np.float32)


# --- Linear Rec.709 <-> OKLab <-> OKLCh ---

def linear_rec709_to_oklab(linear_rgb: np.ndarray, *, fast_f32: bool = False) -> np.ndarray:
    """Convert linear Rec.709/sRGB (D65) directly to OKLab (never re-applies sRGB EOTF!)."""
    if fast_f32:
        rgb = np.asarray(linear_rgb, dtype=np.float32)
        lms = rgb @ _M_LINRGB_TO_LMS_F32.T
        np.cbrt(lms, out=lms)
        return lms @ _M_LMS_TO_OKLAB_F32.T
    rgb = np.asarray(linear_rgb, dtype=np.float64)
    lms = rgb @ _M_LINRGB_TO_LMS.T
    lms_cbrt = np.cbrt(lms)
    return lms_cbrt @ _M_LMS_TO_OKLAB.T


def oklab_to_linear_rec709(oklab: np.ndarray) -> np.ndarray:
    """Convert OKLab directly to linear Rec.709/sRGB (D65)."""
    lab = np.asarray(oklab, dtype=np.float64)
    lms_cbrt = lab @ _M_OKLAB_TO_LMS.T
    lms = lms_cbrt * lms_cbrt * lms_cbrt
    return lms @ _M_LMS_TO_LINRGB.T


def oklab_to_oklch(oklab: np.ndarray, *, fast_f32: bool = False) -> np.ndarray:
    """Convert OKLab (L, a, b) to polar OKLCh (L, C, h_deg in [0, 360))."""
    dt = np.float32 if fast_f32 else np.float64
    lab = np.asarray(oklab, dtype=dt)
    l = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    c = np.hypot(a, b)
    h = np.mod(np.degrees(np.arctan2(b, a)), dt(360.0))
    return np.stack([l, c, h], axis=-1)


def oklch_to_oklab(oklch: np.ndarray) -> np.ndarray:
    """Convert polar OKLCh (L, C, h_deg) to OKLab (L, a, b)."""
    lch = np.asarray(oklch, dtype=np.float64)
    l = lch[..., 0]
    c = lch[..., 1]
    h_rad = np.radians(lch[..., 2])
    a = c * np.cos(h_rad)
    b = c * np.sin(h_rad)
    return np.stack([l, a, b], axis=-1)


def linear_rec709_to_oklch(linear_rgb: np.ndarray, *, fast_f32: bool = False) -> np.ndarray:
    return oklab_to_oklch(linear_rec709_to_oklab(linear_rgb, fast_f32=fast_f32), fast_f32=fast_f32)


def oklch_to_linear_rec709(oklch: np.ndarray) -> np.ndarray:
    return oklab_to_linear_rec709(oklch_to_oklab(oklch))


# --- Direct Linear Rec.709 -> XYZ (D65) -> CIELAB (D65) ---

def linear_rec709_to_xyz_d65(linear_rgb: np.ndarray) -> np.ndarray:
    """Direct matrix conversion Linear Rec.709 -> CIE XYZ (D65, Y=1 white)."""
    return np.asarray(linear_rgb, dtype=np.float64) @ M_REC709_TO_XYZ_D65.T


def xyz_d65_to_cielab(xyz: np.ndarray) -> np.ndarray:
    """Convert CIE XYZ (D65, white Y=1.0) to CIE L*a*b*."""
    eps = (6.0 / 29.0) ** 3
    kappa = (29.0 / 3.0) ** 3
    rel = np.asarray(xyz, dtype=np.float64) / D65_WHITE_XYZ
    # Handle tiny negative values cleanly via signed extension or clamping? Standard CIE uses f(t)=7.787*t+16/116 for t<=eps.
    f = np.where(rel > eps, np.cbrt(np.maximum(rel, 0.0)), (kappa * rel + 16.0) / 116.0)
    l_star = 116.0 * f[..., 1] - 16.0
    a_star = 500.0 * (f[..., 0] - f[..., 1])
    b_star = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([l_star, a_star, b_star], axis=-1)


def linear_rec709_to_cielab(linear_rgb: np.ndarray) -> np.ndarray:
    """Direct Linear Rec.709 -> XYZ (D65) -> CIELAB (NO sRGB transfer applied!)."""
    return xyz_d65_to_cielab(linear_rec709_to_xyz_d65(linear_rgb))


# --- CIEDE2000 (Sharma, Wu & Dalal 2005) ---

def ciede2000(
    lab1: np.ndarray,
    lab2: np.ndarray,
    *,
    k_l: float = 1.0,
    k_c: float = 1.0,
    k_h: float = 1.0,
) -> np.ndarray:
    """Vectorized exact CIEDE2000 color-difference formula (Sharma, Wu & Dalal, 2005)."""
    x1 = np.asarray(lab1, dtype=np.float64)
    x2 = np.asarray(lab2, dtype=np.float64)
    l1, a1, b1 = x1[..., 0], x1[..., 1], x1[..., 2]
    l2, a2, b2 = x2[..., 0], x2[..., 1], x2[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar ** 7
    pow25_7 = 25.0 ** 7
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + pow25_7)))

    ap1 = (1.0 + g) * a1
    ap2 = (1.0 + g) * a2
    cp1 = np.hypot(ap1, b1)
    cp2 = np.hypot(ap2, b2)

    hp1 = np.mod(np.degrees(np.arctan2(b1, ap1)), 360.0)
    hp2 = np.mod(np.degrees(np.arctan2(b2, ap2)), 360.0)
    hp1 = np.where((ap1 == 0.0) & (b1 == 0.0), 0.0, hp1)
    hp2 = np.where((ap2 == 0.0) & (b2 == 0.0), 0.0, hp2)

    dl_p = l2 - l1
    dc_p = cp2 - cp1

    cp_prod = cp1 * cp2
    dh_raw = hp2 - hp1
    dh_p = np.where(
        cp_prod == 0.0,
        0.0,
        np.where(dh_raw > 180.0, dh_raw - 360.0, np.where(dh_raw < -180.0, dh_raw + 360.0, dh_raw)),
    )
    dH_p = 2.0 * np.sqrt(cp_prod) * np.sin(np.radians(0.5 * dh_p))

    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (cp1 + cp2)

    h_sum = hp1 + hp2
    h_abs_diff = np.abs(hp1 - hp2)
    h_bar_p = np.where(
        cp_prod == 0.0,
        h_sum,
        np.where(
            h_abs_diff <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p ** 7
    r_c = 2.0 * np.sqrt(c_bar_p7 / (c_bar_p7 + pow25_7))
    s_l = 1.0 + (0.015 * ((l_bar_p - 50.0) ** 2)) / np.sqrt(20.0 + ((l_bar_p - 50.0) ** 2))
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c

    tl = dl_p / (k_l * s_l)
    tc = dc_p / (k_c * s_c)
    th = dH_p / (k_h * s_h)
    return np.sqrt(np.maximum(tl * tl + tc * tc + th * th + r_t * tc * th, 0.0))
