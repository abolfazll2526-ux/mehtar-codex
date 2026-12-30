"""Gamut pressure analysis, controlled OKLCh gamut mapping, and mandatory ProtectionBundle (Chapter 2, Sections 3 & 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import cv2
import numpy as np

from ..core.buffer import ColorBuffer, FrameTiming, ProtectionState
from ..core.exceptions import InvalidMaskError, ProtectionBlockedError
from ..perceptual_analysis.models import (
    ciede2000,
    linear_rec709_to_cielab,
    linear_rec709_to_oklch,
    oklch_to_linear_rec709,
)

MANDATORY_PROTECTION_CATEGORIES: tuple[str, ...] = (
    "skin",
    "product",
    "logo",
    "brand_color",
    "intentional_lighting",
    "critical_color_info",
)


@dataclass(frozen=True)
class ProtectionMaskSpec:
    """Strict provenance-verified mask container. verified=True alone is NOT sufficient!"""

    mask: np.ndarray  # float32/float64 (H, W) in [0, 1]
    source: str
    method: str
    verifier: str
    frame_index: int
    pts: int | None
    confidence: float
    is_tracker_verified: bool = False  # Never claim tracking quality without real verified tracker!

    def validate(self, timing: FrameTiming, category: str) -> None:
        if not isinstance(self.mask, np.ndarray):
            raise InvalidMaskError(f"[{category}] mask must be numpy.ndarray.")
        expected_shape = (timing.height, timing.width)
        if self.mask.shape != expected_shape:
            raise InvalidMaskError(
                f"[{category}] mask shape {self.mask.shape} does not match frame {expected_shape}."
            )
        if self.mask.dtype.kind not in ("f", "u", "i", "b"):
            raise InvalidMaskError(f"[{category}] unsupported mask dtype {self.mask.dtype}.")
        m = self.mask
        if m.dtype.kind == "f":
            if not np.all(np.isfinite(m)):
                raise InvalidMaskError(f"[{category}] mask contains NaN or Inf.")
        if float(np.min(m)) < 0.0 or float(np.max(m)) > 1.0:
            raise InvalidMaskError(
                f"[{category}] mask values out of [0, 1]: min={float(np.min(m))}, max={float(np.max(m))}."
            )
        if not self.source or not self.source.strip():
            raise InvalidMaskError(f"[{category}] mask missing source provenance.")
        if not self.method or not self.method.strip():
            raise InvalidMaskError(f"[{category}] mask missing generation method.")
        if not self.verifier or not self.verifier.strip():
            raise InvalidMaskError(f"[{category}] mask missing verifier identity.")
        if self.frame_index != timing.frame_index:
            raise InvalidMaskError(
                f"[{category}] mask frame_index {self.frame_index} != buffer frame_index {timing.frame_index}."
            )
        if timing.pts is not None and self.pts is not None and self.pts != timing.pts:
            raise InvalidMaskError(
                f"[{category}] mask pts {self.pts} != buffer pts {timing.pts}."
            )
        if not (0.0 <= self.confidence <= 1.0):
            raise InvalidMaskError(f"[{category}] mask confidence must lie in [0, 1].")


@dataclass(frozen=True)
class ProtectionEntry:
    category: str
    state: ProtectionState
    mask_spec: ProtectionMaskSpec | None = None
    absence_evidence: str | None = None
    absence_verifier: str | None = None
    verified: bool = False  # Explicitly NOT accepted as sole proof!

    def validate(self, timing: FrameTiming) -> None:
        if self.state == ProtectionState.VERIFIED_PRESENT:
            if self.mask_spec is None:
                raise InvalidMaskError(
                    f"[{self.category}] VERIFIED_PRESENT requires a valid mask_spec; bare verified=True is rejected."
                )
            self.mask_spec.validate(timing, self.category)
        elif self.state == ProtectionState.VERIFIED_ABSENT:
            if not self.absence_evidence or len(self.absence_evidence.strip()) < 5:
                raise InvalidMaskError(
                    f"[{self.category}] VERIFIED_ABSENT requires explicit absence_evidence (verified=True alone is rejected)."
                )
            if not self.absence_verifier or not self.absence_verifier.strip():
                raise InvalidMaskError(
                    f"[{self.category}] VERIFIED_ABSENT requires explicit absence_verifier."
                )
        elif self.state == ProtectionState.UNKNOWN:
            return
        else:
            raise InvalidMaskError(f"[{self.category}] unknown state {self.state}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "state": self.state.value,
            "has_mask": self.mask_spec is not None,
            "mask_source": self.mask_spec.source if self.mask_spec else None,
            "mask_method": self.mask_spec.method if self.mask_spec else None,
            "mask_verifier": self.mask_spec.verifier if self.mask_spec else None,
            "mask_coverage": float(np.mean(self.mask_spec.mask > 0.0)) if self.mask_spec else 0.0,
            "mask_full_protected_pixels": int(np.count_nonzero(self.mask_spec.mask == 1.0)) if self.mask_spec else 0,
            "absence_evidence": self.absence_evidence,
            "absence_verifier": self.absence_verifier,
            "tracking_quality": "NOT_ASSESSED",
        }


@dataclass(frozen=True)
class ProtectionBundle:
    """Mandatory protection contract for all 6 sensitive scene categories."""

    entries: dict[str, ProtectionEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [c for c in MANDATORY_PROTECTION_CATEGORIES if c not in self.entries]
        if missing:
            raise InvalidMaskError(f"ProtectionBundle missing mandatory categories: {missing}")

    def validate_for_frame(
        self,
        timing: FrameTiming,
        *,
        affected_categories: tuple[str, ...] = MANDATORY_PROTECTION_CATEGORIES,
    ) -> list[str]:
        """Validate all entries and return categories with UNKNOWN state that affect the operation."""
        unknown_blocking: list[str] = []
        for cat in MANDATORY_PROTECTION_CATEGORIES:
            entry = self.entries[cat]
            entry.validate(timing)
            if cat in affected_categories and entry.state == ProtectionState.UNKNOWN:
                unknown_blocking.append(cat)
        return unknown_blocking

    def combined_mask(self, timing: FrameTiming, *, validate: bool = True) -> np.ndarray:
        """Union (element-wise max) of all VERIFIED_PRESENT protection masks (float32)."""
        present: list[np.ndarray] = []
        for cat in MANDATORY_PROTECTION_CATEGORIES:
            entry = self.entries[cat]
            if validate:
                entry.validate(timing)
            if entry.state == ProtectionState.VERIFIED_PRESENT and entry.mask_spec is not None:
                present.append(entry.mask_spec.mask)
        if not present:
            return np.zeros((timing.height, timing.width), dtype=np.float32)
        if len(present) == 1:
            return np.asarray(present[0], dtype=np.float32)
        out = np.asarray(present[0], dtype=np.float32).copy()
        for pm in present[1:]:
            np.maximum(out, pm, out=out)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "entries": {k: v.to_dict() for k, v in self.entries.items()},
            "tracking_quality": "NOT_ASSESSED",
            "tracking_note": "No validated video tracking tool is attached in v0.1.0; tracking quality MUST NOT be claimed.",
        }


def make_all_unknown_bundle() -> ProtectionBundle:
    return ProtectionBundle(
        entries={
            cat: ProtectionEntry(category=cat, state=ProtectionState.UNKNOWN)
            for cat in MANDATORY_PROTECTION_CATEGORIES
        }
    )


def evaluate_mask_temporal_delta(prev_mask: np.ndarray, curr_mask: np.ndarray) -> dict[str, Any]:
    """Measure frame-to-frame mask stability without claiming tracking quality."""
    pm = np.asarray(prev_mask, dtype=np.float64)
    cm = np.asarray(curr_mask, dtype=np.float64)
    if pm.shape != cm.shape:
        raise InvalidMaskError(f"Mask shape mismatch: {pm.shape} vs {cm.shape}")
    diff = np.abs(cm - pm)
    inter = float(np.sum(np.minimum(pm, cm)))
    union = float(np.sum(np.maximum(pm, cm)))
    return {
        "mean_abs_delta": float(np.mean(diff)),
        "max_abs_delta": float(np.max(diff)),
        "soft_iou": inter / union if union > 1e-12 else 1.0,
        "feathered_fraction_curr": float(np.mean((cm > 0.0) & (cm < 1.0))),
        "tracking_quality": "NOT_ASSESSED",
    }


def apply_protected_mix_exact(
    host_original: np.ndarray,
    proposed: np.ndarray,
    protection_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Blend proposed pixels with host_original guaranteeing BIT-EXACT equality where mask==1.0.

    Optimization (v1.1.0): Zero-copy short-circuit when mask is uniformly 1.0 or 0.0;
    blends ONLY feathered (0 < mask < 1) indices instead of casting the full frame to float64.
    """
    host = np.asarray(host_original)
    prop = np.asarray(proposed, dtype=host.dtype)
    m = np.asarray(protection_mask)
    if host.shape != prop.shape:
        raise ValueError(f"Shape mismatch host={host.shape} vs proposed={prop.shape}")
    if m.shape != host.shape[:2]:
        raise InvalidMaskError(f"Protection mask shape {m.shape} != frame HW {host.shape[:2]}")

    full_prot = m == 1.0
    no_prot = m == 0.0
    n_full = int(np.count_nonzero(full_prot))
    n_none = int(np.count_nonzero(no_prot))
    total = int(m.size)
    n_feathered = total - n_full - n_none

    if n_full == total:
        return host, {
            "fully_protected_pixels": n_full,
            "feathered_pixels": 0,
            "unprotected_pixels": 0,
            "bit_exact_mismatch_on_protected": 0,
            "short_circuited": "all_protected_zero_copy",
        }
    if n_none == total:
        return prop, {
            "fully_protected_pixels": 0,
            "feathered_pixels": 0,
            "unprotected_pixels": n_none,
            "bit_exact_mismatch_on_protected": 0,
            "short_circuited": "all_unprotected_zero_copy",
        }

    # Copy unprotected proposed array only once, write feathered pixels, and restore exact host where mask==1
    out = prop.copy()
    if n_feathered > 0:
        feath = ~(full_prot | no_prot)
        w = m[feath].astype(np.float32)[:, np.newaxis]
        out[feath] = (
            host[feath].astype(np.float32) * w + prop[feath].astype(np.float32) * (np.float32(1.0) - w)
        ).astype(host.dtype)
    if n_full > 0:
        out[full_prot] = host[full_prot]
    bit_diff_prot = int(np.count_nonzero(out[full_prot] != host[full_prot])) if n_full > 0 else 0
    return out, {
        "fully_protected_pixels": n_full,
        "feathered_pixels": n_feathered,
        "unprotected_pixels": n_none,
        "bit_exact_mismatch_on_protected": bit_diff_prot,
        "short_circuited": None,
    }


# --- Exact Rec.709 gamut boundary C_max(L, h) in OKLCh ---

def _in_rec709_01(rgb: np.ndarray, tol: float = 0.0) -> np.ndarray:
    return np.all((rgb >= -tol) & (rgb <= 1.0 + tol), axis=-1)


def c_max_rec709_scalar(L: float, h_deg: float, *, iterations: int = 30) -> float:
    """Compute maximum in-gamut Rec.709 linear [0,1] OKLCh chroma C_max(L, h) via exact bisection."""
    if L <= 0.0 or L >= 1.0:
        return 0.0
    lo, hi = 0.0, 0.50
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        rgb = oklch_to_linear_rec709(np.array([L, mid, h_deg], dtype=np.float64))
        if bool(np.all((rgb >= 0.0) & (rgb <= 1.0))):
            lo = mid
        else:
            hi = mid
    return lo


def c_max_rec709_array(
    L: np.ndarray,
    h_deg: np.ndarray,
    *,
    iterations: int = 24,
    use_lut: bool = True,
    C: np.ndarray | None = None,
) -> np.ndarray:
    """Rec.709 gamut boundary C_max(L, h) via 2D LUT + exact fallback (or exact bisection when use_lut=False)."""
    if not use_lut:
        from .cmax_lut import c_max_rec709_exact_array
        return c_max_rec709_exact_array(L, h_deg, iterations=iterations)
    from .cmax_lut import get_default_cmax_lut
    lut = get_default_cmax_lut()
    c_max, _ = lut.lookup(L, h_deg, C=C, enable_exact_fallback=True)
    return c_max


def relative_chroma_rec709(
    linear_rgb: np.ndarray,
    *,
    use_lut: bool = True,
    fast_f32: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (C_rel, C_max, oklch) against exact Rec.709 [0, 1] gamut boundary."""
    oklch = linear_rec709_to_oklch(linear_rgb, fast_f32=fast_f32)
    L, C, h = oklch[..., 0], oklch[..., 1], oklch[..., 2]
    c_max = c_max_rec709_array(L, h, use_lut=use_lut, C=C)
    dt = np.float32 if fast_f32 else np.float64
    c_rel = np.where(c_max > dt(1e-8), C / np.maximum(c_max, dt(1e-8)), dt(0.0))
    return c_rel, c_max, oklch


@dataclass(frozen=True)
class GamutPressureResult:
    """Advisory gamut-pressure diagnostics sharing ONE exact mask with the optional operator."""

    c_rel_map: np.ndarray
    c_max_map: np.ndarray
    texture_variance_map: np.ndarray
    candidate_mask: np.ndarray  # Shared mask for detector AND operator!
    advisory_only: bool
    evidence_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "advisory_only": self.advisory_only,
            "evidence_summary": dict(self.evidence_summary),
        }


def detect_gamut_pressure(
    linear_rec709_rgb: np.ndarray,
    *,
    boundary_threshold: float = 0.92,
    low_texture_variance_threshold: float = 1e-4,
    semantic_concern_mask: np.ndarray | None = None,
    is_intentional_flat_graphic: bool = False,
    use_lut: bool = True,
    skip_unconcerned_lut: bool = False,
) -> GamutPressureResult:
    """Detect gamut-boundary pressure requiring proximity + texture evidence + semantic context.

    Optimization (v1.1.0): Uses precomputed 2D C_max(L, hue) LUT with exact fallback on
    uncertain/near-boundary/near-BW pixels. Set use_lut=False for pure exact bisection reference.
    """
    from .cmax_lut import get_default_cmax_lut

    rgb = np.asarray(linear_rec709_rgb, dtype=np.float32) if use_lut else np.asarray(linear_rec709_rgb, dtype=np.float64)
    oklch = linear_rec709_to_oklch(rgb, fast_f32=use_lut)
    L = oklch[..., 0]
    C = oklch[..., 1]
    h = oklch[..., 2]

    if is_intentional_flat_graphic:
        sem_ok = np.zeros(rgb.shape[:2], dtype=bool)
    elif semantic_concern_mask is not None:
        sem_ok = np.asarray(semantic_concern_mask, dtype=np.float32) > 0.0
    else:
        sem_ok = np.zeros(rgb.shape[:2], dtype=bool)

    if use_lut:
        lut = get_default_cmax_lut()
        if skip_unconcerned_lut and semantic_concern_mask is not None and not np.any(sem_ok):
            c_max = np.ones(rgb.shape[:2], dtype=np.float32)
            c_rel = np.zeros(rgb.shape[:2], dtype=np.float32)
            fb_stats = {"total_pixels": int(L.size), "lut_only_pixels": 0, "exact_fallback_pixels": 0, "fallback_fraction": 0.0, "used_fast_lut": True, "fallback_reasons": {"skipped_no_concern": int(L.size)}}
        else:
            c_max, fb_obj = lut.lookup(L, h, C=C, enable_exact_fallback=True)
            fb_stats = fb_obj.to_dict()
            c_rel = np.where(c_max > np.float32(1e-8), C / np.maximum(c_max, np.float32(1e-8)), np.float32(0.0))
    else:
        c_max = c_max_rec709_array(L, h, use_lut=False)
        c_rel = np.where(c_max > 1e-8, C / np.maximum(c_max, 1e-8), 0.0)
        fb_stats = {"total_pixels": int(L.size), "lut_only_pixels": 0, "exact_fallback_pixels": int(L.size), "fallback_fraction": 1.0, "used_fast_lut": False, "fallback_reasons": {"reference_exact": int(L.size)}}

    L_f32 = L.astype(np.float32, copy=False)
    mean_l = cv2.blur(L_f32, (5, 5))
    mean_l2 = cv2.blur(L_f32 * L_f32, (5, 5))
    var_l = np.maximum(mean_l2 - mean_l * mean_l, 0.0)

    near_boundary = c_rel >= boundary_threshold
    low_texture = var_l <= low_texture_variance_threshold
    out_of_gamut = np.any((rgb < 0.0) | (rgb > 1.0), axis=-1)

    if is_intentional_flat_graphic:
        candidate = np.zeros(rgb.shape[:2], dtype=bool)
    else:
        candidate = (near_boundary | out_of_gamut) & (low_texture | out_of_gamut) & sem_ok

    summary = {
        "boundary_threshold": boundary_threshold,
        "low_texture_variance_threshold": low_texture_variance_threshold,
        "is_intentional_flat_graphic": is_intentional_flat_graphic,
        "semantic_context_provided": semantic_concern_mask is not None,
        "near_boundary_pixels": int(np.count_nonzero(near_boundary)),
        "out_of_gamut_pixels": int(np.count_nonzero(out_of_gamut)),
        "low_texture_near_boundary_pixels": int(np.count_nonzero(near_boundary & low_texture)),
        "candidate_pixels_flagged": int(np.count_nonzero(candidate)),
        "max_c_rel": float(np.max(c_rel)) if c_rel.size else 0.0,
        "cmax_lookup_stats": fb_stats,
        "note": (
            "Gamut pressure warning is strictly an advisory review suggestion requiring boundary proximity, "
            "texture-loss evidence, and semantic context. Healthy saturated pixels and flat graphics are NOT defects."
        ),
    }
    return GamutPressureResult(
        c_rel_map=c_rel,
        c_max_map=c_max,
        texture_variance_map=var_l,
        candidate_mask=candidate,
        advisory_only=True,
        evidence_summary=summary,
    )


def apply_controlled_gamut_map_op(
    host_buf: ColorBuffer,
    pressure_result: GamutPressureResult,
    protection_bundle: ProtectionBundle,
    *,
    target_c_rel: float = 0.88,
    affected_categories: tuple[str, ...] = MANDATORY_PROTECTION_CATEGORIES,
    explicit_operator_approval: bool = False,
    compute_stats: bool = True,
) -> tuple[ColorBuffer, dict[str, Any]]:
    """Controlled Hue & Lightness-preserving OKLCh chroma mapping using the SHARED detector mask.

    Guarantees (v1.1.0):
    - Requires explicit_operator_approval=True.
    - Blocks if any affected category in ProtectionBundle is UNKNOWN.
    - Short-circuits with ZERO copies/transforms if no pixel is active!
    - Enforces strict in-gamut [0, 1] output via exact fallback on any mapped outlier.
    - Fully protected & unselected pixels remain BIT-FOR-BIT IDENTICAL to host_buf.
    - ΔE00 / neighbor shift diagnostics run only on the active bounding box + 1px halo.
    """
    from .cmax_lut import enforce_in_gamut_rec709_exact

    if not explicit_operator_approval:
        raise ProtectionBlockedError(
            "Gamut pressure detection is advisory only; explicit_operator_approval=True is required to modify pixels."
        )
    unknowns = protection_bundle.validate_for_frame(
        host_buf.timing, affected_categories=affected_categories
    )
    if unknowns:
        raise ProtectionBlockedError(
            f"Operation BLOCKED: ProtectionBundle has UNKNOWN status for categories {unknowns}."
        )

    sel_mask = np.asarray(pressure_result.candidate_mask, dtype=bool)
    prot_mask = protection_bundle.combined_mask(host_buf.timing, validate=False)
    active = sel_mask & (prot_mask < 1.0)
    active_count = int(np.count_nonzero(active))

    if active_count == 0:
        metrics = {
            "shared_mask_pixels": int(np.count_nonzero(sel_mask)),
            "active_modified_pixels": 0,
            "untouched_bit_exact_pixels": int(sel_mask.size),
            "untouched_bit_mismatches": 0,
            "gamut_outliers_fixed_by_exact_fallback": 0,
            "gamut_outliers_remaining": 0,
            "max_delta_e2000": 0.0,
            "mean_delta_e2000_active": 0.0,
            "max_neighbor_delta_e2000_shift": 0.0,
            "banding_newly_flattened_pairs": 0,
            "short_circuited_unchanged": True,
            "protection_bundle": protection_bundle.to_dict(),
        }
        return host_buf, metrics

    # Only copy host frame once; only cast ACTIVE pixels to float64 (zero full-frame float64 cast!)
    out_f32 = host_buf.data.copy()
    sub_rgb = out_f32[active].astype(np.float64)
    sub_oklch = linear_rec709_to_oklch(sub_rgb)
    L = sub_oklch[:, 0]
    C = sub_oklch[:, 1]
    h = sub_oklch[:, 2]
    c_max = pressure_result.c_max_map[active].astype(np.float64)
    c_target = c_max * target_c_rel
    c_new = np.where(
        C > c_target,
        c_target + (C - c_target) / (1.0 + (C - c_target) / np.maximum(c_max * 0.2, 1e-6)),
        C,
    )
    # Hard exact in-gamut guarantee (zero out-of-gamut pixels produced!)
    mapped_rgb, n_gamut_fixed = enforce_in_gamut_rec709_exact(L, c_new, h)
    w_prot = prot_mask[active, np.newaxis].astype(np.float64)
    blended = np.where(w_prot == 0.0, mapped_rgb, sub_rgb * w_prot + mapped_rgb * (1.0 - w_prot))
    out_f32[active] = blended.astype(host_buf.data.dtype)

    mapped_outliers_rem = int(np.count_nonzero(np.any((out_f32[active] < 0.0) | (out_f32[active] > 1.0), axis=-1)))
    # Untouched pixels were never written to in out_f32 = host_buf.data.copy()
    untouched_mismatches = 0

    # Sparse active-region bounding box + 1px halo for ΔE00 / neighbor contrast diagnostics
    ys, xs = np.where(active)
    y0, y1 = max(0, int(ys.min()) - 1), min(host_buf.data.shape[0], int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 1), min(host_buf.data.shape[1], int(xs.max()) + 2)
    lab_before = linear_rec709_to_cielab(np.clip(host_buf.data[y0:y1, x0:x1].astype(np.float64), 0.0, None))
    lab_after = linear_rec709_to_cielab(np.clip(out_f32[y0:y1, x0:x1].astype(np.float64), 0.0, None))
    de_box = ciede2000(lab_before, lab_after)
    act_box = active[y0:y1, x0:x1]
    if lab_before.shape[1] >= 2:
        nbr_before = ciede2000(lab_before[:, :-1, :], lab_before[:, 1:, :])
        nbr_after = ciede2000(lab_after[:, :-1, :], lab_after[:, 1:, :])
        nbr_delta_max = float(np.max(np.abs(nbr_after - nbr_before)))
        banding_new_flat = int(np.count_nonzero((nbr_before > 0.2) & (nbr_after < 0.05)))
    else:
        nbr_delta_max = 0.0
        banding_new_flat = 0

    metrics = {
        "shared_mask_pixels": int(np.count_nonzero(sel_mask)),
        "active_modified_pixels": active_count,
        "untouched_bit_exact_pixels": int(sel_mask.size - active_count),
        "untouched_bit_mismatches": untouched_mismatches,
        "gamut_outliers_fixed_by_exact_fallback": n_gamut_fixed,
        "gamut_outliers_remaining": mapped_outliers_rem,
        "max_delta_e2000": float(np.max(de_box)),
        "mean_delta_e2000_active": float(np.mean(de_box[act_box])),
        "max_neighbor_delta_e2000_shift": nbr_delta_max,
        "banding_newly_flattened_pairs": banding_new_flat,
        "short_circuited_unchanged": False,
        "protection_bundle": protection_bundle.to_dict(),
    }
    derived = host_buf.derive(
        data=out_f32,
        op_name="controlled_oklch_gamut_map",
        parameters={"target_c_rel": target_c_rel, "metrics": metrics},
        notes=[
            "Uses exact shared candidate_mask from detect_gamut_pressure.",
            "Unselected and fully protected pixels copied bit-for-bit from original host input.",
        ],
        copy_data=False,
        compute_stats=compute_stats,
    )
    return derived, metrics
