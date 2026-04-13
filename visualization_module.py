"""Debug plotting utilities for virtual spectrometer and CRT."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from crt_module import CRTResult


def plot_debug_curves(
    transmission_matrix: Dict[str, np.ndarray],
    crt_times: np.ndarray,
    crt_abs_r: np.ndarray,
    crt_result: Optional[CRTResult] = None,
    block: bool = False,
    timeout_sec: float = 0.0,
    save_path: Optional[str] = None,
) -> Optional[str]:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return "matplotlib is not available; skipping debug plots."

    t = transmission_matrix["timestamp"]
    abs_r = transmission_matrix["abs_r"]
    abs_g = transmission_matrix["abs_g"]
    abs_b = transmission_matrix["abs_b"]
    stable = transmission_matrix["stable_mask"].astype(bool)
    melanin_slopes = transmission_matrix["melanin_slope_index"]
    spectral_peaks = transmission_matrix["spectral_peak_index"]
    melanin_fit = transmission_matrix["melanin_fit_bgr"]
    residual = transmission_matrix["spectral_residual_bgr"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax0 = axes[0, 0]
    ax0.plot(t, abs_r, "r-", label="Abs_R")
    ax0.plot(t, abs_g, "g-", label="Abs_G")
    ax0.plot(t, abs_b, "b-", label="Abs_B")
    ax0.scatter(t[stable], abs_r[stable], s=9, c="k", alpha=0.5, label="Stable frames")
    ax0.set_title("Pseudo-Absorbance Curves")
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Absorbance (a.u.)")
    ax0.legend(loc="best")
    ax0.grid(alpha=0.2)

    # Representative frame for melanin-fit + residual display.
    stable_idx = np.flatnonzero(stable)
    idx = int(stable_idx[len(stable_idx) // 2]) if stable_idx.size else len(t) // 2
    x = np.array([0, 1, 2], dtype=np.float32)
    y = np.array([abs_b[idx], abs_g[idx], abs_r[idx]], dtype=np.float32)
    fit = melanin_fit[idx]

    ax1 = axes[0, 1]
    ax1.plot(x, y, "o-", label="Observed Abs (B,G,R)")
    ax1.plot(x, fit, "--", label="Melanin slope fit")
    ax1.bar(x, residual[idx], alpha=0.4, label="Residual")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["B", "G", "R"])
    ax1.set_title("Virtual Spectrometer Decomposition")
    ax1.set_ylabel("Absorbance (a.u.)")
    ax1.legend(loc="best")
    ax1.grid(alpha=0.2)

    ax2 = axes[1, 0]
    ax2.plot(t, melanin_slopes, color="saddlebrown", label="Melanin_Slope_Index")
    ax2.plot(t, spectral_peaks, color="purple", label="Spectral_Peak_Index")
    ax2.set_title("Spectral Indices Over Time")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Index (a.u.)")
    ax2.legend(loc="best")
    ax2.grid(alpha=0.2)

    ax3 = axes[1, 1]
    ax3.plot(crt_times, crt_abs_r, "r-", label="CRT Abs_R")
    if crt_result is not None:
        ax3.axvline(crt_result.release_time, color="k", linestyle="--", label="Release")
        if not np.isnan(crt_result.crt_time_sec):
            ax3.axvline(
                crt_result.release_time + crt_result.crt_time_sec,
                color="g",
                linestyle="--",
                label="90% recovery",
            )
    ax3.set_title("CRT Recovery Curve (Absorbance Domain)")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Abs_R (a.u.)")
    ax3.legend(loc="best")
    ax3.grid(alpha=0.2)

    fig.tight_layout()
    saved_msg: Optional[str] = None
    if save_path:
        try:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=180, bbox_inches="tight")
            saved_msg = f"Debug plot saved: {out_path}"
        except Exception as exc:
            saved_msg = f"Failed to save debug plot: {exc}"
    try:
        if block:
            plt.show()
        else:
            plt.show(block=False)
            # Keep non-blocking plots visible for a short inspection window.
            pause_sec = float(timeout_sec)
            if pause_sec <= 0.0:
                pause_sec = 1.5
            plt.pause(pause_sec)
    except KeyboardInterrupt:
        plt.close(fig)
        return "Plot display interrupted; continuing shutdown."
    return saved_msg
