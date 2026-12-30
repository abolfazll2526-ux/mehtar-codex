"""Deterministic synthetic scene generators for Chapter 1 & 2 validation."""

from __future__ import annotations

import numpy as np

from ..color_management.curves import bt1886_inverse_eotf, slog3_encode
from ..perceptual_analysis.models import oklch_to_linear_rec709


def make_high_key_pastel(height: int = 128, width: int = 128) -> np.ndarray:
    """Display-referred linear Rec.709 high-key pastel gradient scene."""
    x = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]
    y = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
    r = 0.72 + 0.16 * x
    g = 0.70 + 0.14 * y
    b = 0.74 + 0.14 * (1.0 - x)
    rb, gb, bb = np.broadcast_arrays(r, g, b)
    return np.stack([rb, gb, bb], axis=-1).astype(np.float32)


def make_foggy_atmospheric(height: int = 128, width: int = 128) -> np.ndarray:
    """Display-referred linear Rec.709 low-contrast foggy atmospheric scene."""
    x = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]
    y = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
    base = 0.28 + 0.12 * (1.0 - y) + 0.03 * np.sin(x * np.pi * 2.0)
    r = base * 0.96
    g = base * 1.00
    b = base * 1.05
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def make_diverse_skin_tones_linear(height: int = 128, width: int = 192) -> np.ndarray:
    """Synthetic diverse skin-tone patch grid in linear Rec.709 (NOT normalized to 18% gray!)."""
    # Representative Monk-inspired light -> deep linear skin tones in OKLCh
    oklch_patches = [
        (0.86, 0.045, 58.0),
        (0.76, 0.075, 55.0),
        (0.66, 0.095, 52.0),
        (0.55, 0.090, 50.0),
        (0.42, 0.075, 48.0),
        (0.30, 0.055, 46.0),
    ]
    img = np.full((height, width, 3), 0.18, dtype=np.float64)
    pw = width // len(oklch_patches)
    for i, (L, C, h) in enumerate(oklch_patches):
        rgb = np.clip(oklch_to_linear_rec709(np.array([L, C, h])), 0.0, 1.0)
        img[:, i * pw : (i + 1) * pw] = rgb
    return img.astype(np.float32)


def make_small_logo_scene_linear(
    height: int = 128,
    width: int = 128,
    logo_fraction_side: int = 12,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Large neutral/teal background with a tiny saturated brand logo (<1% area) that MUST NOT be pruned."""
    # Muted cyan/teal background (~99% area)
    bg_rgb = np.clip(oklch_to_linear_rec709(np.array([0.48, 0.05, 200.0])), 0.0, 1.0)
    img = np.broadcast_to(bg_rgb, (height, width, 3)).copy()
    # Vivid magenta/crimson brand logo (~0.9% area)
    logo_rgb = np.clip(oklch_to_linear_rec709(np.array([0.55, 0.18, 12.0])), 0.0, 1.0)
    mask = np.zeros((height, width), dtype=np.float32)
    y0, x0 = 10, 10
    img[y0 : y0 + logo_fraction_side, x0 : x0 + logo_fraction_side] = logo_rgb
    mask[y0 : y0 + logo_fraction_side, x0 : x0 + logo_fraction_side] = 1.0
    return img.astype(np.float32), mask, tuple(float(v) for v in logo_rgb)


def make_intentional_neon_scene_linear(height: int = 128, width: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Dark night scene with intentional vivid neon tube + soft glow."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    img = np.full((height, width, 3), 0.025, dtype=np.float64)
    dist = np.abs(xx - width * 0.5)
    core = dist < 4.0
    glow = np.exp(-(dist * dist) / (2.0 * 14.0 * 14.0))
    neon_rgb = np.array([0.95, 0.04, 0.85], dtype=np.float64)
    img += glow[..., None] * neon_rgb * 0.65
    img[core] = neon_rgb
    intent_mask = (dist < 16.0).astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32), intent_mask


def make_twenty_percent_chromatic_frame_linear(height: int = 100, width: int = 100) -> np.ndarray:
    """Exactly 20% vivid orange-red pixels + 80% achromatic gray (tests full-frame area share)."""
    img = np.full((height, width, 3), 0.25, dtype=np.float64)
    orange_lin = np.clip(oklch_to_linear_rec709(np.array([0.65, 0.16, 42.0])), 0.0, 1.0)
    w20 = max(1, int(round(width * 0.20)))
    img[:, :w20] = orange_lin  # 20% of columns for any width
    return img.astype(np.float32)


def make_neutral_monochrome_frame_linear(height: int = 64, width: int = 64) -> np.ndarray:
    """Pure neutral gradient frame (zero chroma)."""
    g = np.linspace(0.05, 0.85, width, dtype=np.float32)
    return np.broadcast_to(g[None, :, None], (height, width, 3)).copy()


def make_moving_soft_mask_sequence(
    num_frames: int = 5,
    height: int = 64,
    width: int = 64,
) -> list[np.ndarray]:
    """Deterministic sequence of feathered circular masks translating smoothly across frames."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    masks: list[np.ndarray] = []
    for i in range(num_frames):
        cx = 16.0 + i * 8.0
        cy = height * 0.5
        r = np.hypot(xx - cx, yy - cy)
        # Fully protected core (r <= 6 -> 1.0), feathered edge (6 < r < 14), unprotected (r >= 14 -> 0.0)
        m = np.where(r <= 6.0, 1.0, np.where(r >= 14.0, 0.0, (14.0 - r) / 8.0))
        masks.append(m.astype(np.float32))
    return masks


def make_synthetic_slog3_camera_frame(height: int = 128, width: int = 128) -> np.ndarray:
    """Synthetic S-Log3 encoded frame containing shadows, 18% gray, skin patch, highlights >1.0, and blue LED."""
    lin = np.full((height, width, 3), 0.18, dtype=np.float64)
    # Shadow strip
    lin[:32, :] = 0.02
    # 18% middle gray band
    lin[32:64, :] = 0.18
    # Skin-like warm patch (scene-linear)
    lin[32:64, 32:96] = np.array([0.36, 0.21, 0.14])
    # Super-white highlight strip (>1.0 valid scene linear!)
    lin[64:96, :64] = np.array([2.5, 2.4, 2.3])
    # Extreme saturated blue LED (triggers AP1 out-of-gamut / RGC!)
    lin[64:96, 64:] = np.array([0.001, 0.02, 4.0])
    # Linear ramp
    ramp = np.logspace(-2.0, 1.0, width, dtype=np.float64)[None, :, None]
    lin[96:, :] = ramp
    return slog3_encode(lin, output_domain="normalized_0_1").astype(np.float32)


def make_synthetic_raw_highlight_frame(height: int = 64, width: int = 64) -> np.ndarray:
    """Synthetic native sensor RAW [0..4095] frame with valid highlight, partial channel clip, and hard-clipped core."""
    raw = np.full((height, width, 3), 1200.0, dtype=np.float64)
    # Valid warm unclipped highlight border (ratio ~ 1.0 : 0.72 : 0.50 in sensor space)
    raw[10:54, 10:54] = np.array([3400.0, 2448.0, 1700.0])
    # Partially clipped ring (Red hits 4095 ceiling, G & B valid!)
    raw[18:46, 18:46] = np.array([4095.0, 2880.0, 2000.0])
    # Burnt-out white core (ALL 3 channels hit 4095 ceiling!)
    raw[26:38, 26:38] = np.array([4095.0, 4095.0, 4095.0])
    return raw


def linear_to_bt1886_display(lin_rgb: np.ndarray) -> np.ndarray:
    return np.clip(bt1886_inverse_eotf(np.clip(lin_rgb, 0.0, 1.0)), 0.0, 1.0).astype(np.float32)
