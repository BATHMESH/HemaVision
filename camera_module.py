"""Camera capture and configuration utilities for transmission imaging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import cv2
import numpy as np


@dataclass
class CameraConfig:
    """Runtime camera controls.

    Manual controls reduce frame-to-frame variability from automatic camera logic.
    """

    camera_index: int = 0
    camera_source: Optional[str] = None
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    manual_exposure: Optional[float] = -6.0
    manual_focus: Optional[float] = 0.0
    manual_white_balance: Optional[float] = 4500.0


class CameraError(RuntimeError):
    """Raised when camera setup or frame capture fails."""


class CameraController:
    """OpenCV camera wrapper with best-effort manual control locking."""

    def __init__(self, config: CameraConfig):
        self.config = config
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_remote_source: bool = False

    def _resolve_source(self) -> Tuple[Union[int, str], bool]:
        source = (self.config.camera_source or "").strip()
        if not source:
            return self.config.camera_index, False

        low = source.lower()
        if low.startswith(("http://", "https://", "rtsp://", "rtmp://")):
            return source, True

        try:
            return int(source), False
        except ValueError:
            # Non-numeric custom source string (for example a stream/file path).
            return source, True

    def open(self) -> None:
        source, is_remote = self._resolve_source()
        self.is_remote_source = is_remote

        if isinstance(source, int):
            # CAP_DSHOW often supports manual property controls better on Windows.
            self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(source)
        else:
            self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            raise CameraError(f"Could not open camera source: {source!r}.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)
        # Network streams do not generally support local camera property writes.
        if not self.is_remote_source:
            self._set_manual_controls()

    def _set_manual_controls(self) -> None:
        if self.cap is None:
            raise CameraError("Camera not initialized.")

        # OpenCV auto-exposure behavior is backend dependent. On DSHOW:
        # 0.25 typically means manual; 0.75 means auto.
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        if self.config.manual_exposure is not None:
            self.cap.set(cv2.CAP_PROP_EXPOSURE, float(self.config.manual_exposure))

        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0.0)
        if self.config.manual_focus is not None:
            self.cap.set(cv2.CAP_PROP_FOCUS, float(self.config.manual_focus))

        self.cap.set(cv2.CAP_PROP_AUTO_WB, 0.0)
        if self.config.manual_white_balance is not None:
            self.cap.set(
                cv2.CAP_PROP_WB_TEMPERATURE,
                float(self.config.manual_white_balance),
            )

    def read(self) -> np.ndarray:
        if self.cap is None:
            raise CameraError("Camera not initialized.")
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise CameraError("Failed to read frame from camera.")
        return frame

    def get_resolution(self) -> Tuple[int, int]:
        if self.cap is None:
            return self.config.width, self.config.height
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.config.width)
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.config.height)
        return w, h

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
