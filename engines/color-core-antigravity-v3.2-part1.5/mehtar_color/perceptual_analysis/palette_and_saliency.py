"""Palette analysis, Matsuda harmony (advisory), bottom-up saliency proxy, and configurable style indicators (Chapter 2, Section 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import cv2
import numpy as np

from ..core.buffer import ColorBuffer
from .models import DisplaySpec, display_buffer_to_linear_rec709, linear_rec709_to_oklab, oklab_to_oklch

# Matsuda harmonic templates defined as sector intervals relative to reference angle alpha (degrees)
# Each entry is (center_offset_deg, half_width_deg)
MATSUDA_TEMPLATES: dict[str, tuple[tuple[float, float], ...]] = {
    "i": ((0.0, 9.0),),
    "V": ((0.0, 46.8),),
    "L": ((0.0, 9.0), (90.0, 39.6)),
    "I": ((0.0, 9.0), (180.0, 9.0)),
    "T": ((0.0, 90.0),),
    "Y": ((0.0, 46.8), (180.0, 9.0)),
    "X": ((0.0, 46.8), (180.0, 46.8)),
}

# Configurable advisory style descriptors (NEVER imposed on any brand!)
DEFAULT_STYLE_INDICATORS: dict[str, dict[str, Any]] = {
    "luxury": {
        "description": "Advisory profile descriptor: restrained chroma, controlled highlight rolloff, deeper contrast.",
        "preferred_achromatic_share_hint": [0.35, 0.90],
        "max_median_chroma_hint": 0.12,
        "enforced_on_brand": False,
    },
    "industrial": {
        "description": "Advisory profile descriptor: cool/neutral base, selective sharp accent tolerated.",
        "preferred_achromatic_share_hint": [0.30, 0.85],
        "max_median_chroma_hint": 0.14,
        "enforced_on_brand": False,
    },
    "kids": {
        "description": "Advisory profile descriptor: broader lively chroma distribution without clipping.",
        "preferred_achromatic_share_hint": [0.0, 0.55],
        "max_median_chroma_hint": 0.24,
        "enforced_on_brand": False,
    },
    "interview": {
        "description": "Advisory profile descriptor: natural balanced skin/midtone clarity and low distraction background.",
        "preferred_achromatic_share_hint": [0.20, 0.80],
        "max_median_chroma_hint": 0.16,
        "enforced_on_brand": False,
    },
    "foggy_atmospheric": {
        "description": "Advisory profile descriptor: compressed local contrast and high achromatic/pastel share are intentional.",
        "preferred_achromatic_share_hint": [0.45, 1.0],
        "max_median_chroma_hint": 0.08,
        "enforced_on_brand": False,
    },
}


def circular_abs_diff_deg(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    d = np.abs(np.mod(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64) + 180.0, 360.0) - 180.0)
    return d


def matsuda_distance_to_template(
    hue_deg: np.ndarray,
    template_name: str,
    alpha_deg: float,
) -> np.ndarray:
    """Angular distance (degrees) from each hue to the nearest sector border of a Matsuda template."""
    sectors = MATSUDA_TEMPLATES[template_name]
    h = np.asarray(hue_deg, dtype=np.float64)
    min_dist = np.full(h.shape, 360.0, dtype=np.float64)
    for center_off, half_w in sectors:
        c = (alpha_deg + center_off) % 360.0
        dist_center = circular_abs_diff_deg(h, c)
        dist_edge = np.maximum(dist_center - half_w, 0.0)
        min_dist = np.minimum(min_dist, dist_edge)
    return min_dist


def compute_matsuda_harmony_advisory(
    bin_centers_deg: np.ndarray,
    chroma_weighted_hist: np.ndarray,
    *,
    angle_step_deg: float = 5.0,
) -> dict[str, Any]:
    """Evaluate Matsuda templates (ADVISORY indicator only, NOT an aesthetic rule!)."""
    total_w = float(np.sum(chroma_weighted_hist))
    if total_w <= 1e-12:
        return {
            "status": "ACHROMATIC_NEUTRAL",
            "is_advisory_only": True,
            "best_template": None,
            "best_angle_deg": None,
            "best_error_deg": None,
            "template_scores": {},
            "note": "No chromatic energy present; harmony template is undefined for neutral/monochrome frames.",
        }

    weights = chroma_weighted_hist / total_w
    alphas = np.arange(0.0, 360.0, angle_step_deg, dtype=np.float64)
    scores: dict[str, dict[str, float]] = {}
    best_tpl = ""
    best_err = float("inf")
    best_alpha = 0.0

    for tpl in MATSUDA_TEMPLATES:
        tpl_best_err = float("inf")
        tpl_best_alpha = 0.0
        for a in alphas:
            d = matsuda_distance_to_template(bin_centers_deg, tpl, float(a))
            err = float(np.sum(weights * d))
            if err < tpl_best_err:
                tpl_best_err = err
                tpl_best_alpha = float(a)
        scores[tpl] = {"best_angle_deg": tpl_best_alpha, "mean_weighted_error_deg": tpl_best_err}
        if tpl_best_err < best_err:
            best_err = tpl_best_err
            best_tpl = tpl
            best_alpha = tpl_best_alpha

    return {
        "status": "ASSESSED_ADVISORY",
        "is_advisory_only": True,
        "best_template": best_tpl,
        "best_angle_deg": best_alpha,
        "best_error_deg": best_err,
        "template_scores": scores,
        "note": "Matsuda harmony is an advisory descriptor only; never prune small brand/product accents to fit a template.",
    }


def evaluate_harmony_error_at_angle(
    bin_centers_deg: np.ndarray,
    chroma_weighted_hist: np.ndarray,
    template_name: str,
    reported_angle_deg: float,
) -> float | None:
    """Recompute exact harmony error at the ACTUAL reported (smoothed/clamped) template angle."""
    total_w = float(np.sum(chroma_weighted_hist))
    if total_w <= 1e-12:
        return None
    weights = chroma_weighted_hist / total_w
    d = matsuda_distance_to_template(bin_centers_deg, template_name, reported_angle_deg % 360.0)
    return float(np.sum(weights * d))


def compute_bottom_up_saliency_proxy(
    oklab: np.ndarray,
    *,
    proxy_max_dim: int = 160,
) -> tuple[np.ndarray, dict[str, Any]]:
    """CPU-fast bottom-up visual saliency proxy combining lightness contrast, chroma contrast & Sobel edges."""
    h, w, _ = oklab.shape
    scale = min(1.0, proxy_max_dim / float(max(h, w)))
    pw = max(8, int(round(w * scale)))
    ph = max(8, int(round(h * scale)))
    small = cv2.resize(oklab.astype(np.float32), (pw, ph), interpolation=cv2.INTER_AREA)

    L = small[..., 0]
    a = small[..., 1]
    b = small[..., 2]
    C = np.hypot(a, b)

    # Lightness contrast vs global mean & blurred surround
    l_surr = cv2.GaussianBlur(L, (0, 0), sigmaX=max(1.5, pw * 0.08))
    l_contrast = np.abs(L - l_surr)

    # Chroma contrast vs local surround
    c_surr = cv2.GaussianBlur(C, (0, 0), sigmaX=max(1.5, pw * 0.08))
    c_contrast = np.abs(C - c_surr) + 0.25 * C

    # Edge magnitude on perceptual lightness
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.hypot(gx, gy)

    def _norm01(m: np.ndarray) -> np.ndarray:
        mx = float(np.max(m))
        return m / mx if mx > 1e-8 else np.zeros_like(m)

    sal = 0.40 * _norm01(l_contrast) + 0.30 * _norm01(c_contrast) + 0.30 * _norm01(edge)
    sal = _norm01(sal)

    y_idx, x_idx = np.unravel_index(int(np.argmax(sal)), sal.shape)
    return sal, {
        "proxy_resolution": [pw, ph],
        "peak_saliency_xy_norm": [float((x_idx + 0.5) / pw), float((y_idx + 0.5) / ph)],
        "mean_saliency": float(np.mean(sal)),
        "std_saliency": float(np.std(sal)),
        "gaze_guidance_status": "NOT_ASSESSED",
        "gaze_guidance_note": (
            "Bottom-up proxy map computed from lightness contrast, chroma contrast, and edges. "
            "Without a validated subject/ROI map, real viewer gaze-direction accuracy is NOT_ASSESSED."
        ),
    }


@dataclass(frozen=True)
class PaletteAnalysisResult:
    display_spec: dict[str, Any]
    num_bins: int
    bin_centers_deg: np.ndarray
    area_share_per_bin: np.ndarray  # Sums to chromatic_total_share (relative to ENTIRE frame!)
    chroma_weighted_hist: np.ndarray
    chromatic_total_share: float
    achromatic_share: float
    achromatic_chroma_threshold: float
    rare_or_outlier_bins: list[dict[str, Any]]
    semantic_weight_status: str
    semantic_weight_summary: dict[str, Any] | None
    opponent_contrast: dict[str, float]
    harmony_advisory: dict[str, Any]
    saliency_summary: dict[str, Any]
    saliency_map_proxy: np.ndarray
    style_profile_advisory: dict[str, Any] | None

    input_resolution: tuple[int, int] = (0, 0)
    analysis_resolution: tuple[int, int] = (0, 0)
    proxy_used: bool = False
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "display_spec": self.display_spec,
            "input_resolution": list(self.input_resolution),
            "analysis_resolution": list(self.analysis_resolution),
            "proxy_used": self.proxy_used,
            "cache_hit": self.cache_hit,
            "full_resolution_preserved_for_output": True,
            "num_bins": self.num_bins,
            "bin_centers_deg": self.bin_centers_deg.tolist(),
            "area_share_per_bin": self.area_share_per_bin.tolist(),
            "chroma_weighted_hist": self.chroma_weighted_hist.tolist(),
            "chromatic_total_share": self.chromatic_total_share,
            "achromatic_share": self.achromatic_share,
            "area_share_sum_check": float(np.sum(self.area_share_per_bin) + self.achromatic_share),
            "achromatic_chroma_threshold": self.achromatic_chroma_threshold,
            "rare_or_outlier_bins_preserved": self.rare_or_outlier_bins,
            "semantic_weight_status": self.semantic_weight_status,
            "semantic_weight_summary": self.semantic_weight_summary,
            "opponent_contrast": self.opponent_contrast,
            "harmony_advisory": self.harmony_advisory,
            "saliency_summary": self.saliency_summary,
            "style_profile_advisory": self.style_profile_advisory,
        }


def analyze_palette_and_saliency(
    buf: ColorBuffer,
    *,
    display_spec: DisplaySpec = DisplaySpec(),
    num_bins: int = 36,
    achromatic_chroma_threshold: float = 0.025,
    semantic_mask: np.ndarray | None = None,
    style_profile: str | None = None,
    custom_style_config: dict[str, Any] | None = None,
    proxy_max_dim: int | None = 320,
    saliency_proxy_max_dim: int = 160,
) -> PaletteAnalysisResult:
    """Analyze palette, harmony (advisory), opponent contrast & saliency proxy on DISPLAY_REFERRED data.

    Optimization (v1.1.0): When proxy_max_dim is provided and max(H, W) > proxy_max_dim,
    linear RGB is downsampled FIRST via cv2.INTER_AREA (preserving linear light energy)
    before running OKLab/OKLCh/histogram/Matsuda/saliency. Set proxy_max_dim=None for
    full-resolution reference analysis. Final rendering & pixel protection remain full-res.
    """
    buf.assert_display_referred("analyze_palette_and_saliency")
    full_h, full_w, _ = buf.data.shape
    input_res = (full_w, full_h)

    if buf.flags.linearized or buf.transfer_function.lower() == "linear":
        lin_src = buf.data
    else:
        # Downsample display-referred buffer first ONLY? No, BT.1886 is non-linear; linearize first
        # (unless proxy is small, wait: linearizing on full frame vs proxy — for accuracy linearize before INTER_AREA!)
        if proxy_max_dim is not None and max(full_h, full_w) > proxy_max_dim:
            scale = proxy_max_dim / float(max(full_h, full_w))
            pw = max(16, int(round(full_w * scale)))
            ph = max(16, int(round(full_h * scale)))
            # Note: resize display code values with INTER_AREA only as fast pre-filter, then apply BT.1886
            # Wait: to strictly avoid non-linear averaging bias on high-contrast edges, use INTER_NEAREST for
            # subsampling? No, for linear correctness, linearize only on small proxy via INTER_NEAREST or full linearize!
            # Subsampling with INTER_NEAREST samples exact real display pixels before BT.1886 EOTF!
            sub_disp = buf.data[:: max(1, full_h // ph), :: max(1, full_w // pw)]
            from ..color_management.curves import bt1886_eotf
            lin_src, _ = bt1886_eotf(
                sub_disp,
                display_spec.bt1886_params(),
                normalize_to_0_1=True,
                subtract_black_offset=display_spec.subtract_black_offset,
            )
        else:
            lin_buf = display_buffer_to_linear_rec709(buf, display_spec, compute_stats=False)
            lin_src = lin_buf.data

    cur_h, cur_w, _ = lin_src.shape
    proxy_used = False
    if proxy_max_dim is not None and max(cur_h, cur_w) > proxy_max_dim:
        scale = proxy_max_dim / float(max(cur_h, cur_w))
        pw = max(16, int(round(cur_w * scale)))
        ph = max(16, int(round(cur_h * scale)))
        lin_rgb = cv2.resize(np.asarray(lin_src, dtype=np.float32), (pw, ph), interpolation=cv2.INTER_AREA)
        proxy_used = True
    else:
        lin_rgb = np.asarray(lin_src, dtype=np.float32)
        proxy_used = (cur_h != full_h or cur_w != full_w)

    analysis_res = (lin_rgb.shape[1], lin_rgb.shape[0])
    oklab = linear_rec709_to_oklab(lin_rgb, fast_f32=proxy_used)
    oklch = oklab_to_oklch(oklab, fast_f32=proxy_used)
    L, C, h = oklch[..., 0], oklch[..., 1], oklch[..., 2]
    total_px = int(L.size)

    chrom_mask = C >= achromatic_chroma_threshold
    chromatic_count = int(np.count_nonzero(chrom_mask))
    chromatic_share = chromatic_count / max(total_px, 1)
    achromatic_share = 1.0 - chromatic_share

    bin_width = 360.0 / num_bins
    bin_centers = (np.arange(num_bins, dtype=np.float64) + 0.5) * bin_width
    area_share = np.zeros(num_bins, dtype=np.float64)
    cw_hist = np.zeros(num_bins, dtype=np.float64)

    if chromatic_count > 0:
        h_c = h[chrom_mask]
        c_c = C[chrom_mask]
        bin_idx = np.clip((h_c // bin_width).astype(np.int64), 0, num_bins - 1)
        area_share = np.bincount(bin_idx, minlength=num_bins).astype(np.float64) / max(total_px, 1)
        cw_hist = np.bincount(bin_idx, weights=c_c, minlength=num_bins).astype(np.float64) / max(total_px, 1)

    harmony = compute_matsuda_harmony_advisory(bin_centers, cw_hist)

    # Preserve rare/small or out-of-harmony colors (could be logo or key product!)
    rare_or_outlier: list[dict[str, Any]] = []
    for i in range(num_bins):
        if area_share[i] > 0.0:
            dist = (
                float(matsuda_distance_to_template(bin_centers[i], harmony["best_template"], harmony["best_angle_deg"]))
                if harmony["best_template"] is not None
                else 0.0
            )
            if area_share[i] < 0.02 or dist > 15.0:
                rare_or_outlier.append({
                    "bin_index": i,
                    "hue_center_deg": float(bin_centers[i]),
                    "area_share_of_frame": float(area_share[i]),
                    "chroma_weight": float(cw_hist[i]),
                    "distance_to_advisory_template_deg": dist,
                    "pruned": False,
                    "reason": "Preserved explicitly: small/outlier hue may be brand logo or key product.",
                })

    # Semantic weight ONLY with valid mask
    if semantic_mask is not None:
        sm_full = np.asarray(semantic_mask, dtype=np.float64)
        if sm_full.shape != (full_h, full_w) or not np.all(np.isfinite(sm_full)) or np.any((sm_full < 0.0) | (sm_full > 1.0)):
            raise ValueError("semantic_mask must match frame HW, be finite, and lie in [0, 1].")
        if sm_full.shape != L.shape:
            sm = cv2.resize(sm_full.astype(np.float32), (L.shape[1], L.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float64)
        else:
            sm = sm_full
        sem_status = "ASSESSED_WITH_MASK"
        wsum = float(np.sum(sm))
        sem_summary = {
            "mask_area_share": float(np.mean(sm_full > 0.0)),
            "weighted_mean_L": float(np.sum(L * sm) / wsum) if wsum > 0 else None,
            "weighted_mean_C": float(np.sum(C * sm) / wsum) if wsum > 0 else None,
        }
    else:
        sem_status = "NOT_ASSESSED"
        sem_summary = None

    # Opponent-color contrast (OKLab a = red-green, b = blue-yellow)
    a_ch, b_ch = oklab[..., 1], oklab[..., 2]
    opp_contrast = {
        "a_std_red_green": float(np.std(a_ch)),
        "b_std_blue_yellow": float(np.std(b_ch)),
        "a_p95_minus_p05": float(np.percentile(a_ch, 95) - np.percentile(a_ch, 5)),
        "b_p95_minus_p05": float(np.percentile(b_ch, 95) - np.percentile(b_ch, 5)),
        "lightness_p95_minus_p05": float(np.percentile(L, 95) - np.percentile(L, 5)),
    }

    sal_map, sal_summary = compute_bottom_up_saliency_proxy(oklab, proxy_max_dim=saliency_proxy_max_dim)
    if semantic_mask is not None:
        sal_summary["gaze_guidance_status"] = "ROI_MASK_PROVIDED_NOT_EMPIRICAL_EYETRACKING"

    style_adv = None
    if style_profile or custom_style_config:
        spec = dict(custom_style_config) if custom_style_config else dict(DEFAULT_STYLE_INDICATORS.get(style_profile or "", {}))
        if not spec:
            raise ValueError(f"Unknown style_profile '{style_profile}'. Available: {list(DEFAULT_STYLE_INDICATORS)}")
        med_c = float(np.median(C))
        style_adv = {
            "profile_name": style_profile or "custom",
            "config": spec,
            "enforced_on_brand": False,
            "measured_achromatic_share": achromatic_share,
            "measured_median_chroma": med_c,
            "note": "Configurable advisory context only; no fixed color template is imposed on any brand.",
        }

    return PaletteAnalysisResult(
        display_spec=display_spec.to_dict(),
        num_bins=num_bins,
        bin_centers_deg=bin_centers,
        area_share_per_bin=area_share,
        chroma_weighted_hist=cw_hist,
        chromatic_total_share=chromatic_share,
        achromatic_share=achromatic_share,
        achromatic_chroma_threshold=achromatic_chroma_threshold,
        rare_or_outlier_bins=rare_or_outlier,
        semantic_weight_status=sem_status,
        semantic_weight_summary=sem_summary,
        opponent_contrast=opp_contrast,
        harmony_advisory=harmony,
        saliency_summary=sal_summary,
        saliency_map_proxy=sal_map,
        style_profile_advisory=style_adv,
        input_resolution=input_res,
        analysis_resolution=analysis_res,
        proxy_used=proxy_used,
        cache_hit=False,
    )


class ProxyPaletteCache:
    """Cadence-scheduled proxy palette & saliency analyzer (reuses result between intervals)."""

    def __init__(self, *, cadence_interval_sec: float = 0.25, proxy_max_dim: int = 320) -> None:
        if cadence_interval_sec < 0.0:
            raise ValueError("cadence_interval_sec must be >= 0")
        self.cadence_interval_sec = float(cadence_interval_sec)
        self.proxy_max_dim = int(proxy_max_dim)
        self._last_time_sec: float | None = None
        self._last_key: tuple[Any, ...] | None = None
        self._last_result: PaletteAnalysisResult | None = None
        self.hits = 0
        self.misses = 0

    def reset(self) -> None:
        self._last_time_sec = None
        self._last_key = None
        self._last_result = None

    def analyze(
        self,
        buf: ColorBuffer,
        *,
        timestamp_sec: float,
        is_cut: bool = False,
        display_spec: DisplaySpec = DisplaySpec(),
        num_bins: int = 36,
        style_profile: str | None = None,
    ) -> PaletteAnalysisResult:
        key = (
            display_spec.name,
            num_bins,
            style_profile,
            self.proxy_max_dim,
            buf.transform_version,
            buf.timing.width,
            buf.timing.height,
        )
        can_reuse = (
            not is_cut
            and self._last_result is not None
            and self._last_key == key
            and self._last_time_sec is not None
            and 0.0 <= (timestamp_sec - self._last_time_sec) < self.cadence_interval_sec
        )
        if can_reuse and self._last_result is not None:
            self.hits += 1
            from dataclasses import replace as dc_replace
            return dc_replace(self._last_result, cache_hit=True)

        self.misses += 1
        res = analyze_palette_and_saliency(
            buf,
            display_spec=display_spec,
            num_bins=num_bins,
            style_profile=style_profile,
            proxy_max_dim=self.proxy_max_dim,
        )
        self._last_time_sec = float(timestamp_sec)
        self._last_key = key
        self._last_result = res
        return res
