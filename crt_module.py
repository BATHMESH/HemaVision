"""Capillary refill time (CRT) analysis in absorbance domain."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


EPS = 1e-6


@dataclass
class CRTResult:
    baseline_abs_r: float
    drop_detected: bool
    press_start_time: float
    release_time: float
    crt_time_sec: float
    crt_first_derivative_slope: float
    area_under_recovery_curve: float
    reoxygenation_abs_slope: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "crt_baseline_abs_r": float(self.baseline_abs_r),
            "crt_drop_detected": float(1.0 if self.drop_detected else 0.0),
            "crt_press_start_time": float(self.press_start_time),
            "crt_release_time": float(self.release_time),
            "crt_time_sec": float(self.crt_time_sec),
            "crt_first_derivative_slope": float(self.crt_first_derivative_slope),
            "area_under_recovery_curve": float(self.area_under_recovery_curve),
            "reoxygenation_abs_slope": float(self.reoxygenation_abs_slope),
        }


def _moving_average(signal: np.ndarray, window: int = 7) -> np.ndarray:
    if len(signal) < 3:
        return signal.copy()
    w = max(3, int(window) | 1)
    kernel = np.ones(w, dtype=np.float64) / w
    return np.convolve(signal, kernel, mode="same")


def _linear_slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x0 = x - x.mean()
    denom = float(np.sum(x0**2)) + EPS
    return float(np.sum(x0 * y) / denom)


def analyze_crt(
    times: np.ndarray,
    red_absorbance: np.ndarray,
    baseline_seconds: float = 1.5,
    drop_fraction: float = 0.08,
) -> CRTResult:
    """Compute CRT metrics from red absorbance refill curve."""
    if len(times) < 5 or len(red_absorbance) < 5:
        raise ValueError("Insufficient CRT samples.")
    if len(times) != len(red_absorbance):
        raise ValueError("times and red_absorbance must have same length.")

    t = np.asarray(times, dtype=np.float64)
    y_raw = np.asarray(red_absorbance, dtype=np.float64)
    y = _moving_average(y_raw, window=7)

    t0 = float(t[0])
    baseline_mask = (t - t0) <= baseline_seconds
    if baseline_mask.sum() < 3:
        baseline_mask[: min(5, len(t))] = True
    baseline = float(np.median(y[baseline_mask]))

    drop_threshold = baseline * (1.0 - drop_fraction)
    drop_candidates = np.flatnonzero(y < drop_threshold)
    drop_detected = drop_candidates.size > 0

    if drop_detected:
        press_start_idx = int(drop_candidates[0])
        release_idx = int(np.argmin(y[press_start_idx:]) + press_start_idx)
    else:
        press_start_idx = int(np.argmin(y))
        release_idx = press_start_idx

    target = 0.9 * baseline
    after_release = np.arange(release_idx, len(y))
    recovery_candidates = after_release[y[after_release] >= target]
    if recovery_candidates.size > 0:
        recovery_idx = int(recovery_candidates[0])
        crt_time = float(t[recovery_idx] - t[release_idx])
    else:
        recovery_idx = len(y) - 1
        crt_time = float("nan")

    dy_dt = np.gradient(y, t + EPS)
    refill_slice = slice(release_idx, recovery_idx + 1)
    refill_y = y[refill_slice]
    refill_t = t[refill_slice]

    crt_slope = float(np.max(dy_dt[refill_slice])) if len(refill_y) > 1 else float("nan")
    deficit = np.maximum(0.0, baseline - refill_y)
    auc = float(np.trapz(deficit, x=refill_t)) if len(refill_t) > 1 else 0.0
    reox_slope = _linear_slope(refill_t, refill_y)

    return CRTResult(
        baseline_abs_r=baseline,
        drop_detected=drop_detected,
        press_start_time=float(t[press_start_idx]),
        release_time=float(t[release_idx]),
        crt_time_sec=crt_time,
        crt_first_derivative_slope=crt_slope,
        area_under_recovery_curve=auc,
        reoxygenation_abs_slope=reox_slope,
    )
