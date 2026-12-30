"""Precomputed 2D C_max(L, hue) lookup table for Rec.709 gamut boundary in OKLCh with exact fallback.

Design guarantees:
- Periodic 0/360 degree hue wrap (continuous across the seam).
- Black (L<=0) and white (L>=1) exact boundaries.
- Per-cell interpolation error bound precomputed against exact bisection at cell midpoints.
- Uncertain pixels (near black/white, high cusp curvature, or near gamut boundary) fall back
  to exact float64 bisection so NO out-of-gamut color is ever produced.
- Self-verification gate disables the fast LUT automatically if critical discrepancy occurs.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any
import threading
import time
import numpy as np

from ..perceptual_analysis.models import (
    _M_LINRGB_TO_LMS,
    _M_LMS_TO_LINRGB,
    _M_LMS_TO_OKLAB,
    _M_OKLAB_TO_LMS,
    oklch_to_linear_rec709,
)

LUT_ALGO_VERSION = "cmax_rec709_oklch_v1.1.0"


def _matrix_fingerprint() -> str:
    h = sha256()
    for m in (_M_LINRGB_TO_LMS, _M_LMS_TO_OKLAB, _M_OKLAB_TO_LMS, _M_LMS_TO_LINRGB):
        h.update(np.ascontiguousarray(m, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def c_max_rec709_exact_array(
    L: np.ndarray,
    h_deg: np.ndarray,
    *,
    iterations: int = 24,
) -> np.ndarray:
    """Reference exact vectorized bisection for Rec.709 [0, 1]^3 C_max(L, h) in float64."""
    l_arr = np.asarray(L, dtype=np.float64)
    h_arr = np.asarray(h_deg, dtype=np.float64)
    shape = l_arr.shape
    l_flat = l_arr.ravel()
    h_flat = np.mod(h_arr.ravel(), 360.0)

    valid = (l_flat > 0.0) & (l_flat < 1.0)
    lo = np.zeros_like(l_flat)
    hi = np.where(valid, 0.50, 0.0)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        h_rad = np.radians(h_flat)
        a = mid * np.cos(h_rad)
        b = mid * np.sin(h_rad)
        l_c = l_flat + _M_OKLAB_TO_LMS[0, 1] * a + _M_OKLAB_TO_LMS[0, 2] * b
        m_c = l_flat + _M_OKLAB_TO_LMS[1, 1] * a + _M_OKLAB_TO_LMS[1, 2] * b
        s_c = l_flat + _M_OKLAB_TO_LMS[2, 1] * a + _M_OKLAB_TO_LMS[2, 2] * b
        l3 = l_c * l_c * l_c
        m3 = m_c * m_c * m_c
        s3 = s_c * s_c * s_c
        r = _M_LMS_TO_LINRGB[0, 0] * l3 + _M_LMS_TO_LINRGB[0, 1] * m3 + _M_LMS_TO_LINRGB[0, 2] * s3
        g = _M_LMS_TO_LINRGB[1, 0] * l3 + _M_LMS_TO_LINRGB[1, 1] * m3 + _M_LMS_TO_LINRGB[1, 2] * s3
        bl = _M_LMS_TO_LINRGB[2, 0] * l3 + _M_LMS_TO_LINRGB[2, 1] * m3 + _M_LMS_TO_LINRGB[2, 2] * s3
        inside = (
            (r >= 0.0) & (r <= 1.0)
            & (g >= 0.0) & (g <= 1.0)
            & (bl >= 0.0) & (bl <= 1.0)
            & valid
        )
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    return lo.reshape(shape)


@dataclass
class CMaxLookupStats:
    total_pixels: int
    lut_only_pixels: int
    exact_fallback_pixels: int
    fallback_fraction: float
    used_fast_lut: bool
    fallback_reasons: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_pixels": self.total_pixels,
            "lut_only_pixels": self.lut_only_pixels,
            "exact_fallback_pixels": self.exact_fallback_pixels,
            "fallback_fraction": self.fallback_fraction,
            "used_fast_lut": self.used_fast_lut,
            "fallback_reasons": dict(self.fallback_reasons),
        }


class CMaxRec709LUT:
    """Thread-safe 2D (L, hue) Rec.709 C_max LUT with midpoint error bounds and exact fallback."""

    def __init__(
        self,
        n_l: int = 513,
        n_h: int = 1440,
        *,
        cache_dir: str | Path | None = None,
        exact_iterations: int = 24,
        auto_verify: bool = True,
    ) -> None:
        self.n_l = int(n_l)
        self.n_h = int(n_h)
        self.exact_iterations = int(exact_iterations)
        self.matrix_hash = _matrix_fingerprint()
        self.key = f"{LUT_ALGO_VERSION}_{self.n_l}x{self.n_h}_{self.matrix_hash}"
        self.cache_path: Path | None = None
        if cache_dir is not None:
            cd = Path(cache_dir)
            cd.mkdir(parents=True, exist_ok=True)
            self.cache_path = cd / f"{self.key}.npz"

        t0 = time.perf_counter()
        self.loaded_from_cache = False
        if self.cache_path is not None and self.cache_path.exists():
            data = np.load(self.cache_path, allow_pickle=False)
            if str(data["key"]) == self.key:
                self.table = data["table"].astype(np.float32, copy=False)
                self.cell_err_bound = data["cell_err_bound"].astype(np.float32, copy=False)
                self.loaded_from_cache = True
            else:
                self._build()
        else:
            self._build()
        self.build_or_load_ms = (time.perf_counter() - t0) * 1000.0

        self.enabled = True
        self.disable_reason: str | None = None
        if auto_verify:
            self.verify_or_disable()

    def _build(self) -> None:
        l_vals = np.linspace(0.0, 1.0, self.n_l, dtype=np.float64)
        h_vals = np.linspace(0.0, 360.0, self.n_h, endpoint=False, dtype=np.float64)
        ll, hh = np.meshgrid(l_vals, h_vals, indexing="ij")
        table64 = c_max_rec709_exact_array(ll, hh, iterations=self.exact_iterations)
        table64[0, :] = 0.0
        table64[-1, :] = 0.0

        # Compute midpoint error bound per cell (n_l - 1, n_h) to identify cusp ridges accurately
        d_l = 1.0 / (self.n_l - 1)
        d_h = 360.0 / self.n_h
        lm_vals = l_vals[:-1] + 0.5 * d_l
        hm_vals = h_vals + 0.5 * d_h
        lmm, hmm = np.meshgrid(lm_vals, hm_vals, indexing="ij")
        exact_mid = c_max_rec709_exact_array(lmm, hmm, iterations=self.exact_iterations)
        # Bilinear prediction at cell midpoint is average of its 4 corners (with periodic hue wrap)
        t00 = table64[:-1, :]
        t01 = np.roll(table64[:-1, :], -1, axis=1)
        t10 = table64[1:, :]
        t11 = np.roll(table64[1:, :], -1, axis=1)
        pred_mid = 0.25 * (t00 + t01 + t10 + t11)
        # Safety multiplier 1.5x accounts for edge/quarter-point deviation
        err_bound = (np.abs(exact_mid - pred_mid) * 1.5).astype(np.float32)

        self.table = table64.astype(np.float32)
        self.cell_err_bound = err_bound
        if self.cache_path is not None:
            np.savez(
                self.cache_path,
                key=np.array(self.key),
                table=self.table,
                cell_err_bound=self.cell_err_bound,
            )

    def _bilinear_interp(self, L: np.ndarray, h_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pure vectorized bilinear interpolation with periodic hue wrap. Returns (c_max, cell_err)."""
        l_clamped = np.clip(np.asarray(L, dtype=np.float32), 0.0, 1.0)
        h_wrapped = np.mod(np.asarray(h_deg, dtype=np.float32), 360.0)

        scale_l = float(self.n_l - 1)
        scale_h = float(self.n_h) / 360.0

        fl = l_clamped * scale_l
        fh = h_wrapped * scale_h

        i0 = np.minimum(fl.astype(np.int32), self.n_l - 2)
        i1 = i0 + 1
        wl = fl - i0

        j0 = np.mod(fh.astype(np.int32), self.n_h)
        j1 = np.mod(j0 + 1, self.n_h)
        wh = fh - np.floor(fh)

        t00 = self.table[i0, j0]
        t01 = self.table[i0, j1]
        t10 = self.table[i1, j0]
        t11 = self.table[i1, j1]

        c0 = t00 + (t01 - t00) * wh
        c1 = t10 + (t11 - t10) * wh
        val = c0 + (c1 - c0) * wl
        # Force exact zero at black and white boundaries
        val = np.where((L <= 0.0) | (L >= 1.0), 0.0, val)
        err = self.cell_err_bound[i0, j0]
        return val, err

    def verify_or_disable(self, *, max_allowed_err: float = 2e-3) -> dict[str, Any]:
        """Self-check LUT integrity on boundaries, 0/360 seam, and falsification point."""
        test_l = np.array([0.0, 1.0, 0.75, 0.5, 0.5, 0.25, 0.85, 0.02, 0.98], dtype=np.float64)
        test_h = np.array([0.0, 180.0, 140.0, 0.0, 359.999, 264.0, 109.7, 30.0, 220.0], dtype=np.float64)
        lut_vals, _ = self._bilinear_interp(test_l, test_h)
        ref_vals = c_max_rec709_exact_array(test_l, test_h, iterations=30)
        max_err = float(np.max(np.abs(lut_vals - ref_vals)))
        seam_diff = float(abs(self._bilinear_interp(np.array([0.6]), np.array([0.0]))[0][0] -
                              self._bilinear_interp(np.array([0.6]), np.array([360.0]))[0][0]))
        ok = (
            max_err <= max_allowed_err
            and seam_diff <= 1e-7
            and float(lut_vals[0]) == 0.0
            and float(lut_vals[1]) == 0.0
        )
        if not ok:
            self.enabled = False
            self.disable_reason = f"LUT self-verify failed: max_err={max_err:.6f}, seam_diff={seam_diff:.2e}"
        return {"ok": ok, "max_err": max_err, "seam_diff": seam_diff, "enabled": self.enabled}

    def lookup(
        self,
        L: np.ndarray,
        h_deg: np.ndarray,
        C: np.ndarray | None = None,
        *,
        fallback_err_threshold: float = 2e-4,
        boundary_fallback_margin: float = 0.004,
        near_boundary_rel: float = 0.92,
        enable_exact_fallback: bool = True,
        force_exact: bool = False,
    ) -> tuple[np.ndarray, CMaxLookupStats]:
        """Query C_max(L, h) via fast bilinear LUT with selective exact bisection fallback."""
        l_arr = np.asarray(L)
        h_arr = np.asarray(h_deg)
        shape = l_arr.shape
        total = int(l_arr.size)

        if force_exact or not self.enabled:
            exact = c_max_rec709_exact_array(l_arr, h_arr, iterations=self.exact_iterations)
            return exact, CMaxLookupStats(
                total_pixels=total,
                lut_only_pixels=0,
                exact_fallback_pixels=total,
                fallback_fraction=1.0 if total else 0.0,
                used_fast_lut=False,
                fallback_reasons={"forced_or_disabled": total},
            )

        c_lut, cell_err = self._bilinear_interp(l_arr, h_arr)
        if not enable_exact_fallback or total == 0:
            return c_lut.astype(np.float64), CMaxLookupStats(
                total_pixels=total,
                lut_only_pixels=total,
                exact_fallback_pixels=0,
                fallback_fraction=0.0,
                used_fast_lut=True,
                fallback_reasons={},
            )

        # Identify uncertain pixels requiring exact reference bisection
        near_bw = (l_arr <= 0.015) | (l_arr >= 0.985)
        high_err = cell_err > fallback_err_threshold
        if C is not None:
            c_arr = np.asarray(C)
            near_edge = (c_arr >= near_boundary_rel * c_lut) | (
                np.abs(c_arr - c_lut) <= np.maximum(2.0 * cell_err, boundary_fallback_margin)
            )
            uncertain = near_bw | high_err | near_edge
            n_edge = int(np.count_nonzero(near_edge))
        else:
            uncertain = near_bw | high_err
            n_edge = 0

        # Never waste bisection on exact black/white (already exact 0.0!)
        uncertain = uncertain & (l_arr > 0.0) & (l_arr < 1.0)
        n_fb = int(np.count_nonzero(uncertain))
        out = c_lut.astype(np.float32, copy=False)
        if n_fb > 0:
            out = out.copy()
            out[uncertain] = c_max_rec709_exact_array(
                l_arr[uncertain], h_arr[uncertain], iterations=self.exact_iterations
            ).astype(np.float32)

        return out, CMaxLookupStats(
            total_pixels=total,
            lut_only_pixels=total - n_fb,
            exact_fallback_pixels=n_fb,
            fallback_fraction=n_fb / max(total, 1),
            used_fast_lut=True,
            fallback_reasons={
                "near_black_white": int(np.count_nonzero(near_bw & (l_arr > 0.0) & (l_arr < 1.0))),
                "high_cell_curvature": int(np.count_nonzero(high_err)),
                "near_gamut_boundary": n_edge,
            },
        )


_GLOBAL_LUT: CMaxRec709LUT | None = None
_GLOBAL_LUT_LOCK = threading.Lock()


def get_default_cmax_lut(cache_dir: str | Path | None = None) -> CMaxRec709LUT:
    global _GLOBAL_LUT
    with _GLOBAL_LUT_LOCK:
        if _GLOBAL_LUT is None:
            default_cache = (
                Path(cache_dir)
                if cache_dir is not None
                else Path(__file__).resolve().parents[2] / ".cache"
            )
            _GLOBAL_LUT = CMaxRec709LUT(cache_dir=default_cache)
        return _GLOBAL_LUT


def enforce_in_gamut_rec709_exact(
    L: np.ndarray,
    C: np.ndarray,
    h_deg: np.ndarray,
    *,
    safety_scale: float = 0.9999,
) -> tuple[np.ndarray, int]:
    """Verify mapped (L, C, h) lies strictly inside Rec.709 [0, 1]^3; fix any outlier via exact bisection."""
    lch = np.stack([L, C, h_deg], axis=-1)
    rgb = oklch_to_linear_rec709(lch)
    out_of_gamut = np.any((rgb < 0.0) | (rgb > 1.0), axis=-1)
    n_fix = int(np.count_nonzero(out_of_gamut))
    if n_fix == 0:
        return rgb, 0
    rgb_fixed = rgb.copy()
    c_exact = c_max_rec709_exact_array(L[out_of_gamut], h_deg[out_of_gamut], iterations=30) * safety_scale
    lch_fix = np.stack([L[out_of_gamut], np.minimum(C[out_of_gamut], c_exact), h_deg[out_of_gamut]], axis=-1)
    rgb_fixed[out_of_gamut] = np.clip(oklch_to_linear_rec709(lch_fix), 0.0, 1.0)
    return rgb_fixed, n_fix
