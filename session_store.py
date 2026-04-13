"""Session-level calibration metadata persistence."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence


@dataclass
class SessionCalibrationRecord:
    subject_id: str
    session_id: str
    timestamp_utc: str
    distance_mm: Optional[float]
    ambient_bgr: Sequence[float]
    i0_bgr: Sequence[float]
    i_reference_rgb: Sequence[float]
    roi_xywh: Sequence[int]
    camera_settings: Dict[str, Any]
    capture_settings: Dict[str, Any]
    notes: str = ""
    model_info: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def make_session_id(subject_id: str, prefix: str = "session") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{subject_id}_{prefix}_{stamp}".strip().lower()
    base = re.sub(r"[^a-z0-9_.-]+", "_", base)
    return base


def save_session_calibration(
    record: SessionCalibrationRecord,
    output_dir: str | Path = "session_calibration",
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    filename = f"{record.session_id}.json"
    file_path = output_path / filename
    file_path.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
    return file_path
