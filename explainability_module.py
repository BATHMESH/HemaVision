"""Explainable Hb estimation utilities (local + global feature attribution)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from hb_model import HemoglobinModel

CONTRIB_EPS = 5e-4


@dataclass
class FeatureContribution:
    feature: str
    value: float
    contribution: float
    direction: str


@dataclass
class ExplainabilityReport:
    method: str
    prediction_hb_g_dl: float
    baseline_hb_g_dl: float
    top_contributions: List[FeatureContribution]
    global_importance: List[Dict[str, float]]
    interpretation: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "method": self.method,
            "prediction_hb_g_dl": float(self.prediction_hb_g_dl),
            "baseline_hb_g_dl": float(self.baseline_hb_g_dl),
            "top_contributions": [asdict(item) for item in self.top_contributions],
            "global_importance": self.global_importance,
            "interpretation": self.interpretation,
        }


def _global_feature_importance(model: HemoglobinModel) -> List[Dict[str, float]]:
    importances = getattr(model.model, "feature_importances_", None)
    if importances is None:
        return []
    rows: List[Dict[str, float]] = []
    for name, imp in zip(model.feature_order, importances):
        rows.append({"feature": str(name), "importance": float(imp)})
    rows.sort(key=lambda x: abs(x["importance"]), reverse=True)
    return rows


def _to_contrib_rows(
    feature_order: List[str],
    x_row: np.ndarray,
    contrib: np.ndarray,
    top_k: int,
) -> List[FeatureContribution]:
    rows: List[FeatureContribution] = []
    for idx, feat in enumerate(feature_order):
        c = float(contrib[idx])
        if c > CONTRIB_EPS:
            direction = "up"
        elif c < -CONTRIB_EPS:
            direction = "down"
        else:
            direction = "neutral"
        rows.append(
            FeatureContribution(
                feature=str(feat),
                value=float(x_row[idx]),
                contribution=c,
                direction=direction,
            )
        )
    rows.sort(key=lambda r: abs(r.contribution), reverse=True)
    if top_k > 0:
        rows = rows[:top_k]
    return rows


def _build_interpretation(
    prediction_hb: float,
    baseline_hb: float,
    top_rows: List[FeatureContribution],
) -> str:
    if not top_rows:
        return (
            f"Hb estimate is {prediction_hb:.2f} g/dL. "
            "Contribution analysis unavailable, so this is reported without feature-level explanation."
        )

    up_rows = [r for r in top_rows if r.contribution > CONTRIB_EPS][:3]
    down_rows = [r for r in top_rows if r.contribution < -CONTRIB_EPS][:3]
    parts: List[str] = [
        f"Model baseline is {baseline_hb:.2f} g/dL, final estimate is {prediction_hb:.2f} g/dL.",
    ]

    if up_rows:
        plus_txt = ", ".join([f"{r.feature} (+{r.contribution:.2f})" for r in up_rows])
        parts.append(f"Primary upward drivers: {plus_txt}.")
    if down_rows:
        minus_txt = ", ".join([f"{r.feature} ({r.contribution:.2f})" for r in down_rows])
        parts.append(f"Primary downward drivers: {minus_txt}.")

    parts.append(
        "Optical interpretation: melanin trend is separated from residual hemoglobin-sensitive components, "
        "and CRT/PPG dynamics add perfusion context instead of relying only on static color."
    )
    return " ".join(parts)


def _try_shap_contrib(
    model: HemoglobinModel,
    x: np.ndarray,
) -> Optional[Tuple[np.ndarray, float]]:
    try:
        import shap  # type: ignore
    except Exception:
        return None

    try:
        explainer = shap.TreeExplainer(model.model)
        raw_values = explainer.shap_values(x)
        if isinstance(raw_values, list):
            raw_values = raw_values[0]
        raw_arr = np.asarray(raw_values, dtype=np.float64).reshape(1, -1)
        expected = explainer.expected_value
        if isinstance(expected, (list, tuple, np.ndarray)):
            expected = np.asarray(expected).reshape(-1)[0]
        base_raw = float(expected)
        return raw_arr[0], base_raw
    except Exception:
        return None


def _sensitivity_contrib(
    model: HemoglobinModel,
    x: np.ndarray,
    rel_step: float = 0.05,
) -> Tuple[np.ndarray, float]:
    x0 = np.asarray(x, dtype=np.float64).reshape(1, -1)
    pred0 = float(model.model.predict(x0)[0])
    contrib = np.zeros(x0.shape[1], dtype=np.float64)

    for i in range(x0.shape[1]):
        v = float(x0[0, i])
        delta = max(abs(v) * rel_step, 1e-4)
        x_plus = x0.copy()
        x_minus = x0.copy()
        x_plus[0, i] = v + delta
        x_minus[0, i] = v - delta
        p_plus = float(model.model.predict(x_plus)[0])
        p_minus = float(model.model.predict(x_minus)[0])
        contrib[i] = 0.5 * (p_plus - p_minus)

    base = float(pred0 - np.sum(contrib))
    return contrib, base


def explain_model_prediction(
    model: HemoglobinModel,
    feature_vector: Dict[str, float],
    prediction_hb_g_dl: float,
    top_k: int = 6,
    prefer_shap: bool = True,
) -> Dict[str, object]:
    x = model._vectorize(feature_vector).astype(np.float64)  # noqa: SLF001
    x_row = x[0]

    shap_result = _try_shap_contrib(model, x) if prefer_shap else None
    if shap_result is not None:
        raw_contrib, base_raw = shap_result
        method = "shap_tree"
    else:
        raw_contrib, base_raw = _sensitivity_contrib(model, x)
        method = "sensitivity_fallback"

    # Calibration is affine, so contributions scale with slope.
    slope = float(model.calibration.slope)
    cal_contrib = raw_contrib * slope
    baseline_hb = float(model.calibration.apply(base_raw))

    rows = _to_contrib_rows(model.feature_order, x_row, cal_contrib, top_k=top_k)
    interpretation = _build_interpretation(prediction_hb_g_dl, baseline_hb, rows)
    report = ExplainabilityReport(
        method=method,
        prediction_hb_g_dl=float(prediction_hb_g_dl),
        baseline_hb_g_dl=float(baseline_hb),
        top_contributions=rows,
        global_importance=_global_feature_importance(model),
        interpretation=interpretation,
    )
    return report.to_dict()


def explain_heuristic_prediction(
    feature_vector: Dict[str, float],
    prediction_hb_g_dl: float,
    top_k: int = 6,
) -> Dict[str, object]:
    peak = float(feature_vector.get("spectral_peak_index_mean", 0.2))
    hb_ratio = float(feature_vector.get("hb_ratio_mean", 1.0))
    crt_time = float(feature_vector.get("crt_time_sec", 2.0))
    crt_slope = float(feature_vector.get("crt_first_derivative_slope", 0.1))
    absorbance_var = float(feature_vector.get("absorbance_variance_mean", 0.05))
    crt_val = 2.0 if np.isnan(crt_time) else crt_time

    # Mirrors the heuristic in main.py.
    contrib_map: Dict[str, float] = {
        "hb_ratio_mean": float(2.1 * np.tanh(hb_ratio - 1.0)),
        "spectral_peak_index_mean": float(1.4 * peak),
        "crt_first_derivative_slope": float(0.5 * np.tanh(crt_slope)),
        "crt_time_sec": float(-0.35 * max(0.0, crt_val - 2.0)),
        "absorbance_variance_mean": float(-0.75 * absorbance_var),
    }

    ppg_hosi = float(feature_vector.get("ppg_hosi", float("nan")))
    if np.isfinite(ppg_hosi):
        contrib_map["ppg_hosi"] = float(0.02 * (ppg_hosi - 50.0))
    ppg_ratio = float(feature_vector.get("ppg_red_ir_ratio", float("nan")))
    if np.isfinite(ppg_ratio):
        contrib_map["ppg_red_ir_ratio"] = float(0.9 * np.tanh(2.0 * (ppg_ratio - 1.0)))
    ppg_reg = float(feature_vector.get("ppg_pulse_regularity", float("nan")))
    if np.isfinite(ppg_reg):
        contrib_map["ppg_pulse_regularity"] = float(0.5 * (np.clip(ppg_reg, 0.0, 1.0) - 0.5))
    ppg_valid = float(feature_vector.get("ppg_valid", float("nan")))
    if np.isfinite(ppg_valid) and ppg_valid < 0.5:
        contrib_map["ppg_valid_penalty"] = -0.2

    base = 11.6
    rows: List[FeatureContribution] = []
    for feat, contrib in contrib_map.items():
        if contrib > CONTRIB_EPS:
            direction = "up"
        elif contrib < -CONTRIB_EPS:
            direction = "down"
        else:
            direction = "neutral"
        rows.append(
            FeatureContribution(
                feature=feat,
                value=float(feature_vector.get(feat, np.nan)),
                contribution=float(contrib),
                direction=direction,
            )
        )
    rows.sort(key=lambda r: abs(r.contribution), reverse=True)
    if top_k > 0:
        rows = rows[:top_k]

    interpretation = _build_interpretation(prediction_hb_g_dl, base, rows)
    report = ExplainabilityReport(
        method="heuristic_rule",
        prediction_hb_g_dl=float(prediction_hb_g_dl),
        baseline_hb_g_dl=float(base),
        top_contributions=rows,
        global_importance=[],
        interpretation=interpretation,
    )
    return report.to_dict()


def save_explanation_report(report: Dict[str, object], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out
