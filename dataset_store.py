"""Utilities for appending labeled training rows to CSV datasets."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Tuple


def append_training_row(csv_path: str | Path, row: Dict[str, object]) -> Tuple[Path, int]:
    """Append one labeled sample row to CSV.

    Behavior:
    - If file does not exist, creates it with row keys as header order.
    - If file exists, uses existing header order and ignores extra row keys.
    - Raises if existing header contains required fields not present in row.
    """
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8", newline="") as rf:
            reader = csv.DictReader(rf)
            fieldnames = reader.fieldnames or []
        missing = [f for f in fieldnames if f not in row]
        if missing:
            raise ValueError(f"Training CSV header expects missing fields: {missing}")
        write_header = False
    else:
        fieldnames = list(row.keys())
        write_header = True

    with path.open("a", encoding="utf-8", newline="") as wf:
        writer = csv.DictWriter(wf, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})

    return path, len(fieldnames)
