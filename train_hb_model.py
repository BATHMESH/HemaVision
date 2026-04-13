"""Train hemoglobin RF model with CV metrics and confidence calibration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from hb_model import Calibration, ConfidenceCalibration, DEFAULT_FEATURE_ORDER, HemoglobinModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RF hemoglobin model with calibration.")
    parser.add_argument("--data-csv", type=str, required=True, help="CSV with features and Hb label.")
    parser.add_argument("--target-col", type=str, default="hb_g_dl")
    parser.add_argument("--feature-cols", type=str, default="", help="Comma-separated feature columns. Defaults to hb_model.DEFAULT_FEATURE_ORDER.")
    parser.add_argument("--model-out", type=str, default="hb_rf_model.joblib")
    parser.add_argument("--metrics-out", type=str, default="hb_rf_metrics.json")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-depth", type=int, default=12)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--confidence-min-error", type=float, default=0.05)
    return parser.parse_args()


def _parse_feature_cols(arg: str) -> List[str]:
    cols = [c.strip() for c in arg.split(",") if c.strip()]
    return cols if cols else list(DEFAULT_FEATURE_ORDER)


def load_dataset(csv_path: str, feature_cols: Sequence[str], target_col: str) -> Tuple[np.ndarray, np.ndarray]:
    rows: List[Dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows.extend(reader)

    if not rows:
        raise ValueError("Dataset is empty.")

    x = np.empty((len(rows), len(feature_cols)), dtype=np.float32)
    y = np.empty(len(rows), dtype=np.float32)
    for i, row in enumerate(rows):
        try:
            y[i] = float(row[target_col])
        except KeyError as exc:
            raise KeyError(f"Missing target column '{target_col}' in CSV.") from exc
        except Exception as exc:
            raise ValueError(f"Row {i + 2}: invalid target '{row.get(target_col)}'.") from exc

        for j, col in enumerate(feature_cols):
            if col not in row:
                raise KeyError(f"Missing feature column '{col}' in CSV.")
            try:
                x[i, j] = float(row[col])
            except Exception as exc:
                raise ValueError(f"Row {i + 2}: invalid feature '{col}' value '{row[col]}'.") from exc

    return x, y


def _tree_uncertainty(model: RandomForestRegressor, x: np.ndarray) -> np.ndarray:
    preds = np.array([est.predict(x) for est in model.estimators_], dtype=np.float64)
    return preds.std(axis=0).astype(np.float32)


def _fit_output_calibration(y_true: np.ndarray, y_pred: np.ndarray) -> Calibration:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    p0 = p - p.mean()
    denom = float(np.sum(p0**2)) + 1e-9
    slope = float(np.sum(p0 * (y - y.mean())) / denom)
    intercept = float(y.mean() - slope * p.mean())
    return Calibration(slope=slope, intercept=intercept)


def _confidence_table(conf: np.ndarray, abs_err: np.ndarray, bins: int = 5) -> List[Dict[str, float]]:
    q = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(conf, q)
    table: List[Dict[str, float]] = []
    for i in range(bins):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        if i == bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if not np.any(mask):
            continue
        table.append(
            {
                "conf_min": lo,
                "conf_max": hi,
                "count": int(mask.sum()),
                "mean_conf": float(np.mean(conf[mask])),
                "mean_abs_error": float(np.mean(abs_err[mask])),
            }
        )
    return table


def train_and_evaluate(args: argparse.Namespace) -> Dict[str, object]:
    feature_cols = _parse_feature_cols(args.feature_cols)
    x, y = load_dataset(args.data_csv, feature_cols, args.target_col)
    n = len(y)
    if n < max(10, args.n_splits):
        raise ValueError(f"Need at least {max(10, args.n_splits)} samples, got {n}.")

    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.random_state)
    oof_pred = np.zeros(n, dtype=np.float32)
    oof_unc = np.zeros(n, dtype=np.float32)

    for train_idx, val_idx in kf.split(x):
        model = RandomForestRegressor(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=args.random_state,
            n_jobs=-1,
        )
        model.fit(x[train_idx], y[train_idx])
        pred = model.predict(x[val_idx]).astype(np.float32)
        unc = _tree_uncertainty(model, x[val_idx])
        oof_pred[val_idx] = pred
        oof_unc[val_idx] = unc

    raw_mae = float(mean_absolute_error(y, oof_pred))
    raw_rmse = float(np.sqrt(mean_squared_error(y, oof_pred)))
    raw_r2 = float(r2_score(y, oof_pred))

    output_cal = _fit_output_calibration(y, oof_pred)
    oof_cal = output_cal.apply(oof_pred)
    cal_mae = float(mean_absolute_error(y, oof_cal))
    cal_rmse = float(np.sqrt(mean_squared_error(y, oof_cal)))
    cal_r2 = float(r2_score(y, oof_cal))

    abs_err = np.abs(y - oof_cal)
    conf_cal = ConfidenceCalibration.fit(oof_unc, abs_err, min_error=args.confidence_min_error)
    conf_scores = np.array([conf_cal.confidence(float(u)) for u in oof_unc], dtype=np.float32)
    conf_table = _confidence_table(conf_scores, abs_err, bins=5)

    final_rf = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
        n_jobs=-1,
    )
    final_rf.fit(x, y)

    hb_model = HemoglobinModel(
        model=final_rf,
        feature_order=feature_cols,
        calibration=output_cal,
        confidence_calibration=conf_cal,
    )
    hb_model.save(args.model_out)

    metrics = {
        "samples": int(n),
        "features": feature_cols,
        "target_col": args.target_col,
        "model_out": args.model_out,
        "cv_raw": {"mae": raw_mae, "rmse": raw_rmse, "r2": raw_r2},
        "cv_calibrated": {"mae": cal_mae, "rmse": cal_rmse, "r2": cal_r2},
        "output_calibration": {"slope": output_cal.slope, "intercept": output_cal.intercept},
        "confidence_calibration": {
            "slope": conf_cal.slope,
            "intercept": conf_cal.intercept,
            "error_scale": conf_cal.error_scale,
            "min_error": conf_cal.min_error,
        },
        "confidence_bins": conf_table,
    }
    return metrics


def main() -> None:
    args = parse_args()
    metrics = train_and_evaluate(args)
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Model saved: {args.model_out}")
    print(f"Metrics saved: {args.metrics_out}")
    print(
        "CV calibrated -> "
        f"MAE: {metrics['cv_calibrated']['mae']:.4f}, "
        f"RMSE: {metrics['cv_calibrated']['rmse']:.4f}, "
        f"R2: {metrics['cv_calibrated']['r2']:.4f}"
    )


if __name__ == "__main__":
    main()
