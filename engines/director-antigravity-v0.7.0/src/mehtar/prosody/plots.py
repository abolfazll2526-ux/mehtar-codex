"""Multi-panel matplotlib Agg evidence plotter for Phase 4 prosody analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_prosody_chart(
    *,
    source_id: str,
    samples: np.ndarray,
    sr: int,
    prosody: dict[str, Any],
    events: list[dict[str, Any]],
    out_path: Path,
) -> str:
    """Render 4-panel waveform + RMS + valid F0 + onset strength PNG chart."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = prosody["frames"]
    t_f = np.array([f["t"] for f in frames], dtype=np.float64)
    rms_db = np.array([f["rms_dbfs"] for f in frames], dtype=np.float64)
    f0_vals = np.array([f["f0_hz"] if f["f0_hz"] is not None else np.nan for f in frames], dtype=np.float64)
    onset_s = np.array([f["onset_strength"] for f in frames], dtype=np.float64)

    # Downsample waveform lightly if long for clean fast plotting.
    step = max(1, samples.size // 6000)
    t_w = np.arange(0, samples.size, step) / float(sr)
    y_w = samples[::step]

    fig, axes = plt.subplots(4, 1, figsize=(12, 7.6), sharex=True, facecolor="#11151d")
    for ax in axes:
        ax.set_facecolor("#161c27")
        ax.tick_params(colors="#cdd6e4", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#2c374c")
        ax.grid(True, color="#232c3d", linewidth=0.5, alpha=0.8)

    # Shade UNKNOWN quarantine spans in amber, emphasis peaks in pink vertical line.
    for ev in events:
        if ev["category"] == "unknown_quarantine":
            for ax in axes:
                ax.axvspan(ev["start_sec"], ev["end_sec"], color="#f5b971", alpha=0.14)
        elif ev["event_type"] == "acoustic_emphasis_peak":
            for ax in axes:
                ax.axvline(ev["details"].get("peak_sec", ev["start_sec"]), color="#f8c8dc", linestyle="--", linewidth=0.9, alpha=0.85)
        elif ev["event_type"] == "phrase_boundary_candidate":
            axes[0].axvline(ev["start_sec"], color="#bfe9ff", linestyle=":", linewidth=1.1, alpha=0.9)

    axes[0].plot(t_w, y_w, color="#8ed1fc", linewidth=0.6)
    axes[0].set_ylabel("Waveform", color="#eef2f7", fontsize=9)
    axes[0].set_title(
        f"{source_id} — Acoustic Rhythm & Prosody (NO ASR TEXT | NO CUTS | Speaker=UNKNOWN)",
        color="#fff8ed",
        fontsize=11,
        pad=8,
    )

    med_db = prosody["baseline"]["voiced_rms_median_dbfs"]
    axes[1].plot(t_f, rms_db, color="#7be495", linewidth=1.0, label="RMS dBFS")
    axes[1].axhline(med_db, color="#d9c7fa", linestyle="--", linewidth=0.9, label=f"Voiced med ({med_db} dB)")
    axes[1].set_ylabel("RMS (dBFS)", color="#eef2f7", fontsize=9)
    axes[1].legend(loc="upper right", fontsize=7.5, facecolor="#1d2534", labelcolor="#eef2f7")

    axes[2].plot(t_f, f0_vals, color="#f8c8dc", linewidth=1.2, label="Valid F0 (Hz)")
    if prosody["baseline"]["f0_median_hz"] is not None:
        axes[2].axhline(prosody["baseline"]["f0_median_hz"], color="#bfe9ff", linestyle="--", linewidth=0.8, label=f"F0 med ({prosody['baseline']['f0_median_hz']} Hz)")
    axes[2].set_ylabel("F0 (Hz)", color="#eef2f7", fontsize=9)
    axes[2].legend(loc="upper right", fontsize=7.5, facecolor="#1d2534", labelcolor="#eef2f7")

    axes[3].plot(t_f, onset_s, color="#d9c7fa", linewidth=0.9, label="Onset strength")
    for ot in prosody["onset_times_sec"]:
        axes[3].axvline(ot, color="#bfe9ff", alpha=0.22, linewidth=0.6)
    axes[3].set_ylabel("Onset", color="#eef2f7", fontsize=9)
    axes[3].set_xlabel("Time (seconds — original 16kHz / PTS timebase)", color="#eef2f7", fontsize=9)
    axes[3].legend(loc="upper right", fontsize=7.5, facecolor="#1d2534", labelcolor="#eef2f7")

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(out_path.resolve())
