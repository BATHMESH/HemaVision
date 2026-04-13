"""Hemoglobin regression model wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor


DEFAULT_FEATURE_ORDER = [
    "spectral_peak_index_mean",
    "melanin_slope_index_mean",
    "hb_ratio_mean",
    "normalized_r_mean",
    "lab_a_mean",
    "hsv_s_mean",
    "crt_time_sec",
    "crt_first_derivative_slope",
    "area_under_recovery_curve",
    "reoxygenation_abs_slope",
    "absorbance_variance_mean",
    "stable_frame_fraction",
    "motion_mean",
]


@dataclass
class Calibration:
    """Placeholder calibration transform.

    In production, tune slope/intercept against lab reference hemoglobin data.
    """

    slope: float = 1.0
    intercept: float = 0.0

    def apply(self, value: float) -> float:
        return self.slope * value + self.intercept


@dataclass
class ConfidenceCalibration:
    """Maps RF uncertainty to expected error and confidence."""

    slope: float = 1.0
    intercept: float = 0.0
    error_scale: float = 1.0
    min_error: float = 0.05

    @classmethod
    def fit(cls, uncertainty: np.ndarray, abs_error: np.ndarray, min_error: float = 0.05) -> "ConfidenceCalibration":
        u = np.asarray(uncertainty, dtype=np.float64).ravel()
        e = np.asarray(abs_error, dtype=np.float64).ravel()
        mask = np.isfinite(u) & np.isfinite(e)
        if mask.sum() < 3:
            scale = float(np.nanmedian(e[mask])) if mask.any() else 1.0
            return cls(error_scale=max(scale, 1e-3), min_error=float(min_error))

        x = u[mask]
        y = e[mask]
        x0 = x - x.mean()
        denom = float(np.sum(x0**2)) + 1e-9
        slope = float(np.sum(x0 * (y - y.mean())) / denom)
        intercept = float(y.mean() - slope * x.mean())
        slope = max(0.0, slope)
        intercept = max(0.0, intercept)

        est = np.maximum(float(min_error), slope * x + intercept)
        scale = float(np.percentile(est, 75))
        scale = max(scale, 1e-3)
        return cls(slope=slope, intercept=intercept, error_scale=scale, min_error=float(min_error))

    def estimate_error(self, uncertainty: float) -> float:
        est = self.slope * float(uncertainty) + self.intercept
        return float(max(self.min_error, est))

    def confidence(self, uncertainty: float) -> float:
        err = self.estimate_error(uncertainty)
        return float(np.exp(-err / (self.error_scale + 1e-9)))


class HemoglobinModel:
    def __init__(
        self,
        model: Optional[RandomForestRegressor] = None,
        feature_order: Optional[Iterable[str]] = None,
        calibration: Optional[Calibration] = None,
        confidence_calibration: Optional[ConfidenceCalibration] = None,
    ):
        self.model = model or RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )
        self.feature_order = list(feature_order or DEFAULT_FEATURE_ORDER)
        self.calibration = calibration or Calibration()
        self.confidence_calibration = confidence_calibration or ConfidenceCalibration()

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(x, y)

    def _vectorize(self, feature_dict: Dict[str, float]) -> np.ndarray:
        vector = [float(feature_dict.get(k, np.nan)) for k in self.feature_order]
        arr = np.asarray(vector, dtype=np.float32)
        if np.isnan(arr).any():
            missing = [k for k, v in zip(self.feature_order, arr) if np.isnan(v)]
            raise ValueError(f"Missing required features: {missing}")
        return arr.reshape(1, -1)

    def predict_raw(self, feature_dict: Dict[str, float]) -> float:
        x = self._vectorize(feature_dict)
        pred = float(self.model.predict(x)[0])
        return pred

    def predict(self, feature_dict: Dict[str, float]) -> float:
        raw = self.predict_raw(feature_dict)
        return float(self.calibration.apply(raw))

    def _prediction_uncertainty(self, x: np.ndarray) -> float:
        estimators = getattr(self.model, "estimators_", None)
        if estimators is None or len(estimators) == 0:
            return float("nan")
        preds = np.array([est.predict(x)[0] for est in estimators], dtype=np.float64)
        return float(np.std(preds))

    def predict_with_confidence(self, feature_dict: Dict[str, float]) -> Dict[str, float]:
        x = self._vectorize(feature_dict)
        raw = float(self.model.predict(x)[0])
        calibrated = float(self.calibration.apply(raw))
        uncertainty = self._prediction_uncertainty(x)
        if np.isnan(uncertainty):
            uncertainty = 0.0
        estimated_error = self.confidence_calibration.estimate_error(uncertainty)
        confidence = self.confidence_calibration.confidence(uncertainty)
        return {
            "prediction": calibrated,
            "raw_prediction": raw,
            "uncertainty": float(uncertainty),
            "estimated_error": float(estimated_error),
            "model_confidence": float(np.clip(confidence, 0.0, 1.0)),
        }

    def save(self, path: str | Path) -> None:
        payload = {
            "model": self.model,
            "feature_order": self.feature_order,
            "calibration": self.calibration,
            "confidence_calibration": self.confidence_calibration,
        }
        joblib.dump(payload, str(path))

    @classmethod
    def load(cls, path: str | Path) -> "HemoglobinModel":
        payload = joblib.load(str(path))
        return cls(
            model=payload["model"],
            feature_order=payload.get("feature_order", DEFAULT_FEATURE_ORDER),
            calibration=payload.get("calibration", Calibration()),
            confidence_calibration=payload.get("confidence_calibration", ConfidenceCalibration()),
        )
