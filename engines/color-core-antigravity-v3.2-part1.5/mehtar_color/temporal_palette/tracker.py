"""Temporal palette stability: real-time EMA, 0/360 wrap, harmony hysteresis, cut reset (Chapter 2, Section 5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from ..perceptual_analysis.palette_and_saliency import (
    MATSUDA_TEMPLATES,
    compute_matsuda_harmony_advisory,
    evaluate_harmony_error_at_angle,
)


def wrap_deg_360(angle: float) -> float:
    return float(angle % 360.0)


def shortest_signed_angle_delta_deg(from_deg: float, to_deg: float) -> float:
    """Shortest signed angular change from -> to in (-180, 180]."""
    return float(((to_deg - from_deg) + 180.0) % 360.0 - 180.0)


def circular_ema_angle_deg(prev_deg: float, curr_deg: float, alpha: float) -> float:
    """EMA interpolation respecting 0/360 circular wrap."""
    delta = shortest_signed_angle_delta_deg(prev_deg, curr_deg)
    return wrap_deg_360(prev_deg + alpha * delta)


@dataclass
class TemporalPaletteState:
    ema_cw_hist: np.ndarray | None = None
    ema_area_share: np.ndarray | None = None
    ema_achromatic_share: float = 1.0
    last_time_sec: float | None = None
    active_template: str | None = None
    active_angle_deg: float | None = None
    candidate_template: str | None = None
    candidate_dwell_sec: float = 0.0


class TemporalPaletteTracker:
    """Real-time-dependent EMA circular hue tracker with cut reset & harmony hysteresis."""

    def __init__(
        self,
        *,
        tau_sec: float = 0.5,
        angle_tau_sec: float = 0.35,
        hysteresis_margin_deg: float = 2.0,
        hysteresis_dwell_sec: float = 0.25,
        cut_l1_threshold: float = 0.65,
        achromatic_eps: float = 1e-6,
    ) -> None:
        if tau_sec <= 0.0 or angle_tau_sec <= 0.0:
            raise ValueError("EMA time constants tau_sec and angle_tau_sec must be > 0.")
        self.tau_sec = float(tau_sec)
        self.angle_tau_sec = float(angle_tau_sec)
        self.hysteresis_margin_deg = float(hysteresis_margin_deg)
        self.hysteresis_dwell_sec = float(hysteresis_dwell_sec)
        self.cut_l1_threshold = float(cut_l1_threshold)
        self.achromatic_eps = float(achromatic_eps)
        self.state = TemporalPaletteState()

    def reset(self) -> None:
        self.state = TemporalPaletteState()

    def update(
        self,
        *,
        timestamp_sec: float,
        bin_centers_deg: np.ndarray,
        area_share_per_bin: np.ndarray,
        chroma_weighted_hist: np.ndarray,
        achromatic_share: float,
        is_cut: bool = False,
        evidence_valid: bool = True,
    ) -> dict[str, Any]:
        """Update temporal palette state using real elapsed time dt (NOT frame count!)."""
        if not evidence_valid:
            return {
                "status": "NO_EVIDENCE",
                "timestamp_sec": timestamp_sec,
                "cut_reset": False,
                "active_template": self.state.active_template,
                "reported_angle_deg": self.state.active_angle_deg,
                "recomputed_error_deg": None,
                "note": "Input frame flagged invalid/missing evidence; state preserved without inventing data.",
            }

        area_curr = np.asarray(area_share_per_bin, dtype=np.float64)
        cw_curr = np.asarray(chroma_weighted_hist, dtype=np.float64)
        centers = np.asarray(bin_centers_deg, dtype=np.float64)
        achrom_curr = float(achromatic_share)

        # Validate full-frame area share contract (e.g. 20% chromatic must sum to 0.20, NOT 1.0!)
        total_area_check = float(np.sum(area_curr) + achrom_curr)
        if abs(total_area_check - 1.0) > 1e-3:
            raise ValueError(
                f"area_share_per_bin + achromatic_share must equal 1.0 (full frame), got {total_area_check:.6f}."
            )

        cut_detected = bool(is_cut)
        if not cut_detected and self.state.ema_area_share is not None:
            l1 = float(np.sum(np.abs(area_curr - self.state.ema_area_share))) + abs(
                achrom_curr - self.state.ema_achromatic_share
            )
            if l1 >= self.cut_l1_threshold:
                cut_detected = True

        dt = 0.0
        if cut_detected or self.state.last_time_sec is None:
            self.reset()
            alpha = 1.0
            alpha_ang = 1.0
        else:
            dt = float(timestamp_sec - self.state.last_time_sec)
            if dt < 0.0:
                raise ValueError(f"Non-monotonic timestamp: {timestamp_sec} < {self.state.last_time_sec}")
            alpha = float(1.0 - np.exp(-dt / self.tau_sec))
            alpha_ang = float(1.0 - np.exp(-dt / self.angle_tau_sec))

        if self.state.ema_cw_hist is None or self.state.ema_area_share is None:
            self.state.ema_cw_hist = cw_curr.copy()
            self.state.ema_area_share = area_curr.copy()
            self.state.ema_achromatic_share = achrom_curr
        else:
            self.state.ema_cw_hist = (1.0 - alpha) * self.state.ema_cw_hist + alpha * cw_curr
            self.state.ema_area_share = (1.0 - alpha) * self.state.ema_area_share + alpha * area_curr
            self.state.ema_achromatic_share = (1.0 - alpha) * self.state.ema_achromatic_share + alpha * achrom_curr

        self.state.last_time_sec = float(timestamp_sec)
        chrom_total_ema = float(np.sum(self.state.ema_area_share))

        if float(np.sum(self.state.ema_cw_hist)) <= self.achromatic_eps:
            self.state.active_template = None
            self.state.active_angle_deg = None
            self.state.candidate_template = None
            self.state.candidate_dwell_sec = 0.0
            return {
                "status": "ACHROMATIC_NEUTRAL",
                "timestamp_sec": timestamp_sec,
                "dt_sec": dt,
                "alpha_ema": alpha,
                "cut_reset": cut_detected,
                "chromatic_area_share_of_frame": chrom_total_ema,
                "achromatic_share_of_frame": self.state.ema_achromatic_share,
                "area_share_sum_check": chrom_total_ema + self.state.ema_achromatic_share,
                "active_template": None,
                "reported_angle_deg": None,
                "recomputed_error_deg": None,
            }

        raw_harmony = compute_matsuda_harmony_advisory(centers, self.state.ema_cw_hist)
        best_tpl = raw_harmony["best_template"]
        best_ang = float(raw_harmony["best_angle_deg"])
        best_err = float(raw_harmony["best_error_deg"])

        # Hysteresis on template switching
        if self.state.active_template is None:
            self.state.active_template = best_tpl
            self.state.active_angle_deg = best_ang
            self.state.candidate_template = None
            self.state.candidate_dwell_sec = 0.0
        elif best_tpl != self.state.active_template:
            curr_err = float(raw_harmony["template_scores"][self.state.active_template]["mean_weighted_error_deg"])
            if best_err + self.hysteresis_margin_deg < curr_err:
                if self.state.candidate_template == best_tpl:
                    self.state.candidate_dwell_sec += dt
                else:
                    self.state.candidate_template = best_tpl
                    self.state.candidate_dwell_sec = dt
                if self.state.candidate_dwell_sec >= self.hysteresis_dwell_sec:
                    self.state.active_template = best_tpl
                    self.state.active_angle_deg = best_ang
                    self.state.candidate_template = None
                    self.state.candidate_dwell_sec = 0.0
            else:
                self.state.candidate_template = None
                self.state.candidate_dwell_sec = 0.0
        else:
            self.state.candidate_template = None
            self.state.candidate_dwell_sec = 0.0

        # Smooth active angle around 0/360 wrap toward optimal angle of active template
        target_active_angle = float(raw_harmony["template_scores"][self.state.active_template]["best_angle_deg"])
        if self.state.active_angle_deg is None:
            self.state.active_angle_deg = target_active_angle
        else:
            self.state.active_angle_deg = circular_ema_angle_deg(
                self.state.active_angle_deg, target_active_angle, alpha_ang
            )

        # CRITICAL INVARIANT: Recompute harmony error on the ACTUAL reported (smoothed/hysteresis) angle!
        recomputed_err = evaluate_harmony_error_at_angle(
            centers,
            self.state.ema_cw_hist,
            self.state.active_template,
            self.state.active_angle_deg,
        )

        return {
            "status": "ASSESSED_ADVISORY",
            "timestamp_sec": timestamp_sec,
            "dt_sec": dt,
            "alpha_ema": alpha,
            "alpha_angle_ema": alpha_ang,
            "cut_reset": cut_detected,
            "chromatic_area_share_of_frame": chrom_total_ema,
            "achromatic_share_of_frame": self.state.ema_achromatic_share,
            "area_share_sum_check": chrom_total_ema + self.state.ema_achromatic_share,
            "ema_area_share_per_bin": self.state.ema_area_share.tolist(),
            "active_template": self.state.active_template,
            "raw_best_template": best_tpl,
            "raw_best_angle_deg": best_ang,
            "reported_angle_deg": self.state.active_angle_deg,
            "recomputed_error_deg": recomputed_err,
            "raw_best_error_deg": best_err,
            "candidate_template": self.state.candidate_template,
            "candidate_dwell_sec": self.state.candidate_dwell_sec,
        }
