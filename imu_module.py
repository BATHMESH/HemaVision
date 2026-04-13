"""IMU sidecar loading utilities for motion-aware confidence scoring."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class IMUSeries:
    times_sec: np.ndarray
    gyro_mag: np.ndarray


def _norm_col(name: str) -> str:
    s = str(name).strip().lstrip("\ufeff").lower()
    return "".join(ch for ch in s if ch.isalnum())


def _first_present(cols: Sequence[str], names: Sequence[str]) -> str:
    colset = {_norm_col(c): c for c in cols}
    for n in names:
        key = _norm_col(n)
        if key in colset:
            return colset[key]
    raise KeyError(f"None of required columns found: {list(names)}")


def load_imu_csv(path: str | Path, time_unit: str = "s") -> IMUSeries:
    """Load IMU CSV and compute gyro magnitude time series.

    Expected columns (any matching alias is accepted):
    - time: timestamp | time | t | timestamp_ms | time_ms
    - gyro: gyro_x/gx + gyro_y/gy + gyro_z/gz
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"IMU file not found: {p}")

    rows: List[Dict[str, str]] = []
    # utf-8-sig tolerates BOM-prefixed CSV exported by some tools.
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows.extend(reader)
    if not rows:
        raise ValueError("IMU CSV is empty.")

    cols = list(rows[0].keys())
    t_col = _first_present(cols, ["timestamp", "time", "t", "timestamp_ms", "time_ms", "ts", "ts_ms"])
    gx_col = _first_present(cols, ["gyro_x", "gx", "gyroscope_x"])
    gy_col = _first_present(cols, ["gyro_y", "gy", "gyroscope_y"])
    gz_col = _first_present(cols, ["gyro_z", "gz", "gyroscope_z"])

    t: List[float] = []
    gx: List[float] = []
    gy: List[float] = []
    gz: List[float] = []
    for i, r in enumerate(rows):
        try:
            t.append(float(r[t_col]))
            gx.append(float(r[gx_col]))
            gy.append(float(r[gy_col]))
            gz.append(float(r[gz_col]))
        except Exception as exc:
            raise ValueError(f"Invalid IMU row at line {i + 2}.") from exc

    times = np.asarray(t, dtype=np.float64)
    if time_unit.lower() == "ms":
        times = times / 1000.0
    elif time_unit.lower() != "s":
        raise ValueError("time_unit must be 's' or 'ms'.")
    times = times - float(times[0])

    gx_arr = np.asarray(gx, dtype=np.float64)
    gy_arr = np.asarray(gy, dtype=np.float64)
    gz_arr = np.asarray(gz, dtype=np.float64)
    mag = np.sqrt(gx_arr * gx_arr + gy_arr * gy_arr + gz_arr * gz_arr)

    order = np.argsort(times)
    times = times[order]
    mag = mag[order]
    return IMUSeries(times_sec=times.astype(np.float32), gyro_mag=mag.astype(np.float32))
