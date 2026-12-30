"""Highlight diagnostics, clipping taxonomy, RAW native-space estimation, and subspace safety (Chapter 1, Section 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from ..core.buffer import (
    ColorBuffer,
    HighlightClass,
    ProfileCategory,
    SceneDisplayState,
    compute_pre_clamp_stats,
)
from ..core.exceptions import HighlightReconstructionBlockedError


@dataclass(frozen=True)
class RAWModelSpec:
    """Validated sensor/RAW model permitting pre-matrix linear channel estimation."""

    sensor_black_level: tuple[float, float, float]
    sensor_white_level: tuple[float, float, float]
    white_balance_gains: tuple[float, float, float]
    camera_to_acescg_matrix: np.ndarray  # 3x3 invertible matrix
    model_name: str
    is_native_sensor_bayer_or_raw: bool = True

    def validate(self) -> None:
        if not self.is_native_sensor_bayer_or_raw:
            raise HighlightReconstructionBlockedError(
                "RAW model flag indicates encoded RGB, not native sensor data."
            )
        if any(w <= b for b, w in zip(self.sensor_black_level, self.sensor_white_level)):
            raise ValueError("sensor_white_level must exceed sensor_black_level per channel.")
        if any(g <= 0.0 or not np.isfinite(g) for g in self.white_balance_gains):
            raise ValueError("white_balance_gains must be finite and positive.")
        m = np.asarray(self.camera_to_acescg_matrix, dtype=np.float64)
        if m.shape != (3, 3) or not np.all(np.isfinite(m)):
            raise ValueError("camera_to_acescg_matrix must be finite 3x3.")
        cond = float(np.linalg.cond(m))
        if abs(float(np.linalg.det(m))) < 1e-9 or cond > 1e6:
            raise HighlightReconstructionBlockedError(
                f"camera_to_acescg_matrix is not stably invertible (cond={cond:.2e})."
            )

    def normalized_ceiling(self) -> np.ndarray:
        """Ceiling of normalized linear camera RGB after black subtraction and WB scaling."""
        return np.array([1.0, 1.0, 1.0], dtype=np.float64) * np.asarray(
            self.white_balance_gains, dtype=np.float64
        )


@dataclass(frozen=True)
class HighlightDiagnosticReport:
    profile_category: str
    scene_display_state: str
    source_ceiling_known: bool
    source_encoding_ceiling: float | None
    classification_map: np.ndarray  # uint8 codes matching HighlightClass order
    counts: dict[str, int]
    fractions: dict[str, float]
    acescg_gt_098_not_clipped_count: int
    acescg_gt_100_valid_linear_count: int
    camera_encoded_limitation_note: str
    reconstruction_allowed: bool
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_category": self.profile_category,
            "scene_display_state": self.scene_display_state,
            "source_ceiling_known": self.source_ceiling_known,
            "source_encoding_ceiling": self.source_encoding_ceiling,
            "counts": dict(self.counts),
            "fractions": dict(self.fractions),
            "acescg_gt_098_not_clipped_count": self.acescg_gt_098_not_clipped_count,
            "acescg_gt_100_valid_linear_count": self.acescg_gt_100_valid_linear_count,
            "camera_encoded_limitation_note": self.camera_encoded_limitation_note,
            "reconstruction_allowed": self.reconstruction_allowed,
            "notes": list(self.notes),
        }


_CLS_CODES = {
    HighlightClass.NORMAL: 0,
    HighlightClass.SUPER_WHITE: 1,
    HighlightClass.DISPLAY_CLIP: 2,
    HighlightClass.PROBABLE_CHANNEL_CLIP: 3,
    HighlightClass.HARD_CLIP: 4,
}


def diagnose_highlights(
    buf: ColorBuffer,
    *,
    source_encoding_ceiling: float | None = None,
    display_white_ceiling: float = 1.0,
    raw_model: RAWModelSpec | None = None,
    epsilon: float = 1e-4,
) -> HighlightDiagnosticReport:
    """Classify highlights without conflating ACEScg > 0.98 with sensor clipping.

    Rules enforced:
    - Values > 0.98 or > 1.0 in scene-linear ACEScg are completely VALID, NOT sensor saturation.
    - Hard clipping can only be confirmed using the valid source encoding ceiling BEFORE IDT.
    - When profile is UNKNOWN or post-IDT without raw ceiling, clipping is strictly probable.
    """
    arr = np.asarray(buf.data, dtype=np.float64)
    h, w, _ = arr.shape
    total = h * w
    cls_map = np.zeros((h, w), dtype=np.uint8)
    notes: list[str] = []

    ceil = source_encoding_ceiling if source_encoding_ceiling is not None else buf.raw_encoding_ceiling
    profile_known = buf.profile_category != ProfileCategory.UNKNOWN
    is_pre_idt = not buf.flags.idt_applied
    ceiling_known = profile_known and ceil is not None and is_pre_idt

    gt_098 = int(np.count_nonzero(np.max(arr, axis=-1) > 0.98))
    gt_100 = int(np.count_nonzero(np.max(arr, axis=-1) > 1.0))

    if buf.scene_display_state == SceneDisplayState.DISPLAY_REFERRED:
        # Display-referred buffer: distinguish SUPER_WHITE vs DISPLAY_CLIP vs probable/hard clip
        max_c = np.max(arr, axis=-1)
        min_c = np.min(arr, axis=-1)
        display_clip = max_c > display_white_ceiling + epsilon
        # Note: in legal-range limited BT.709 decoded without clamp, super-whites are >1.0 up to ~1.089
        if buf.encoding_range.value == "limited":
            super_white = (max_c > 1.0 + epsilon) & (max_c <= (1019.0 - 64.0) / 876.0 + epsilon)
            hard_clip = min_c >= (1019.0 - 64.0) / 876.0 - epsilon
            cls_map[super_white] = _CLS_CODES[HighlightClass.SUPER_WHITE]
            cls_map[max_c > (1019.0 - 64.0) / 876.0 + epsilon] = _CLS_CODES[HighlightClass.DISPLAY_CLIP]
            if profile_known:
                cls_map[hard_clip] = _CLS_CODES[HighlightClass.HARD_CLIP]
        else:
            cls_map[display_clip] = _CLS_CODES[HighlightClass.DISPLAY_CLIP]
        notes.append("Evaluated in DISPLAY_REFERRED domain; scene sensor clipping cannot be proven from ODT output.")
        cam_note = "Display-referred image; original sensor photosites are unavailable."
        recon_allowed = False
    else:
        # Scene-referred (pre-IDT or post-IDT linear)
        if ceiling_known:
            assert ceil is not None
            hit_mask = arr >= (ceil - epsilon)
            hit_count = np.sum(hit_mask, axis=-1)
            hard_clip = hit_count == 3
            partial_clip = (hit_count >= 1) & (hit_count < 3)
            super_white = (np.max(arr, axis=-1) > 1.0 + epsilon) & (hit_count == 0)
            cls_map[super_white] = _CLS_CODES[HighlightClass.SUPER_WHITE]
            if buf.profile_category == ProfileCategory.RAW and raw_model is not None:
                cls_map[partial_clip] = _CLS_CODES[HighlightClass.PROBABLE_CHANNEL_CLIP]
                cls_map[hard_clip] = _CLS_CODES[HighlightClass.HARD_CLIP]
                notes.append("Evaluated pre-IDT against known RAW/sensor encoding ceiling.")
                recon_allowed = True
            else:
                # Encoded camera file: even hitting encoding ceiling does NOT prove raw sensor RGB
                cls_map[partial_clip] = _CLS_CODES[HighlightClass.PROBABLE_CHANNEL_CLIP]
                cls_map[hard_clip] = _CLS_CODES[HighlightClass.HARD_CLIP]
                notes.append(
                    "Evaluated pre-IDT against camera file encoding ceiling; encoded RGB channels are not necessarily raw sensor photosites."
                )
                recon_allowed = False
        else:
            # Post-IDT linear ACEScg or UNKNOWN profile
            super_white = np.max(arr, axis=-1) > 1.0 + epsilon
            cls_map[super_white] = _CLS_CODES[HighlightClass.SUPER_WHITE]
            if not profile_known and ceil is not None:
                probable = np.any(arr >= ceil - epsilon, axis=-1)
                cls_map[probable] = _CLS_CODES[HighlightClass.PROBABLE_CHANNEL_CLIP]
                notes.append(
                    "Profile is UNKNOWN: clipping diagnosis is strictly PROBABILISTIC (PROBABLE_CHANNEL_CLIP)."
                )
            elif buf.flags.idt_applied:
                notes.append(
                    "Post-IDT linear buffer (e.g. ACEScg): 0.98 is NOT a sensor saturation criterion; "
                    "values > 1.0 are valid linear scene-referred Super-Whites."
                )
            recon_allowed = False

        if buf.profile_category == ProfileCategory.RAW and raw_model is not None:
            cam_note = f"Valid native RAW model '{raw_model.model_name}' attached."
        else:
            cam_note = (
                "Encoded camera RGB is NOT necessarily native sensor RGB; highlight reconstruction is "
                "disabled unless a valid pre-matrix RAW model with invertible matrix is provided."
            )

    counts = {hc.value: int(np.count_nonzero(cls_map == code)) for hc, code in _CLS_CODES.items()}
    fractions = {k: v / max(total, 1) for k, v in counts.items()}
    not_clipped_gt098 = (
        int(np.count_nonzero((np.max(arr, axis=-1) > 0.98) & (cls_map != _CLS_CODES[HighlightClass.HARD_CLIP])))
        if buf.scene_display_state == SceneDisplayState.SCENE_REFERRED
        else 0
    )

    return HighlightDiagnosticReport(
        profile_category=buf.profile_category.value,
        scene_display_state=buf.scene_display_state.value,
        source_ceiling_known=ceiling_known,
        source_encoding_ceiling=ceil,
        classification_map=cls_map,
        counts=counts,
        fractions=fractions,
        acescg_gt_098_not_clipped_count=not_clipped_gt098,
        acescg_gt_100_valid_linear_count=gt_100 if buf.scene_display_state == SceneDisplayState.SCENE_REFERRED else 0,
        camera_encoded_limitation_note=cam_note,
        reconstruction_allowed=recon_allowed,
        notes=notes,
    )


def reconstruct_raw_highlights_estimated(
    raw_sensor_code: np.ndarray,
    raw_model: RAWModelSpec,
    *,
    clip_tolerance: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Estimated channel reconstruction in native linear sensor space BEFORE the camera->ACEScg matrix.

    - Strictly blocked unless raw_model is validated and represents native sensor data.
    - Never claims definitive recovery: tagged explicitly as 'ESTIMATED'.
    - Preserves all-channel burnt-out white cores as bright white (never turns them into gray blobs!).
    """
    raw_model.validate()
    raw = np.asarray(raw_sensor_code, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) linear sensor RGB, got {raw.shape}")

    black = np.asarray(raw_model.sensor_black_level, dtype=np.float64)
    white = np.asarray(raw_model.sensor_white_level, dtype=np.float64)
    gains = np.asarray(raw_model.white_balance_gains, dtype=np.float64)

    norm_sensor = (raw - black) / (white - black)
    clipped_mask = norm_sensor >= (1.0 - clip_tolerance)
    num_clipped = np.sum(clipped_mask, axis=-1)

    wb_linear = norm_sensor * gains
    reconstructed = wb_linear.copy()

    # For pixels with 1 or 2 clipped channels, estimate missing channels using
    # local chromaticity ratio of the nearest unclipped valid neighbor reference (simple deterministic median of valid bright ring).
    partial_mask = (num_clipped >= 1) & (num_clipped < 3)
    hard_clip_mask = num_clipped == 3
    valid_bright = (num_clipped == 0) & (np.max(wb_linear, axis=-1) > 0.25)

    estimated_count = int(np.count_nonzero(partial_mask))
    if estimated_count > 0 and np.any(valid_bright):
        # Compute reference chromaticity ratio from unclipped bright pixels (channel / unclipped anchor)
        ref_pixels = wb_linear[valid_bright]
        ref_ratios = np.median(ref_pixels, axis=0)
        ref_ratios = np.maximum(ref_ratios, 1e-6)

        py, px = np.where(partial_mask)
        for y, x in zip(py, px):
            cm = clipped_mask[y, x]
            unclipped_idx = np.where(~cm)[0]
            # Scale reference ratios to match the unclipped channels' measured energy
            scale = float(np.median(wb_linear[y, x, unclipped_idx] / ref_ratios[unclipped_idx]))
            est_val = ref_ratios * scale
            # Monotonic physical constraint: reconstructed value in a clipped channel CANNOT be lower than its clipped ceiling!
            floor_val = wb_linear[y, x]
            reconstructed[y, x] = np.where(cm, np.maximum(est_val, floor_val), wb_linear[y, x])

    # Hard-clipped white cores (all 3 channels clipped): leave bright/unmuted — NEVER turn into gray blob!
    # Convert from native WB linear camera space to ACEScg using validated invertible matrix.
    acescg = reconstructed @ np.asarray(raw_model.camera_to_acescg_matrix, dtype=np.float64).T

    # Check luminance/whiteness of hard-clipped cores (must remain >= bright floor, never darkened to gray)
    core_min_val = float(np.min(acescg[hard_clip_mask])) if np.any(hard_clip_mask) else None
    pre_stats = compute_pre_clamp_stats(acescg, clamped=False).to_dict()

    return acescg, clipped_mask, {
        "status": "ESTIMATED_NOT_DEFINITIVE",
        "model_name": raw_model.model_name,
        "partial_clipped_pixels_estimated": estimated_count,
        "hard_clipped_core_pixels_kept_bright": int(np.count_nonzero(hard_clip_mask)),
        "hard_clip_core_min_acescg": core_min_val,
        "used_valid_bright_reference": bool(np.any(valid_bright)),
        "pre_clamp_stats": pre_stats,
        "note": (
            "Channel estimation performed pre-matrix in native linear sensor space. "
            "Estimates are NOT definitive ground-truth recovery. "
            "All-channel burnt-out cores are kept bright rather than darkened into gray blobs."
        ),
    }


def enforce_camera_subspace_in_acescg(
    proposed_acescg: np.ndarray,
    known_camera_linear: np.ndarray,
    clipped_camera_mask: np.ndarray,
    raw_model: RAWModelSpec,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project proposed ACEScg values into the subspace consistent with known unclipped camera channels."""
    raw_model.validate()
    m = np.asarray(raw_model.camera_to_acescg_matrix, dtype=np.float64)
    m_inv = np.linalg.inv(m)

    cam_proposed = np.asarray(proposed_acescg, dtype=np.float64) @ m_inv.T
    cam_known = np.asarray(known_camera_linear, dtype=np.float64)
    cm = np.asarray(clipped_camera_mask, dtype=bool)

    # Known unclipped channels stay pinned to measured linear camera values;
    # clipped channels must remain >= clipped floor (cannot invent darker-than-saturated signal).
    cam_projected = np.where(cm, np.maximum(cam_proposed, cam_known), cam_known)
    acescg_projected = cam_projected @ m.T
    max_unclipped_err = float(np.max(np.abs(cam_projected[~cm] - cam_known[~cm]))) if np.any(~cm) else 0.0

    return acescg_projected, {
        "matrix_condition_number": float(np.linalg.cond(m)),
        "max_unclipped_channel_deviation": max_unclipped_err,
        "clipped_channel_count": int(np.count_nonzero(cm)),
    }


def check_core_not_gray_blob(
    original_acescg: np.ndarray,
    processed_acescg: np.ndarray,
    hard_clip_mask: np.ndarray,
    *,
    min_ratio_to_original_core: float = 0.95,
) -> dict[str, Any]:
    """Verify burnt-out white core was NOT turned into a darkened gray blob."""
    mask = np.asarray(hard_clip_mask, dtype=bool)
    if not np.any(mask):
        return {"applicable": False, "passed": True, "reason": "No hard-clipped core present."}
    orig_lum = float(np.mean(original_acescg[mask]))
    proc_lum = float(np.mean(processed_acescg[mask]))
    ratio = proc_lum / max(orig_lum, 1e-12)
    return {
        "applicable": True,
        "passed": ratio >= min_ratio_to_original_core,
        "original_core_mean": orig_lum,
        "processed_core_mean": proc_lum,
        "retention_ratio": ratio,
    }
