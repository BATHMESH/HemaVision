"""PPG serial receiver and systolic-phase gating utilities."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional

try:
    import serial  # type: ignore[import]
    from serial import SerialException  # type: ignore[import]
except Exception:  # pragma: no cover - handled at runtime in start()
    serial = None  # type: ignore[assignment]

    class SerialException(Exception):
        pass


def _safe_float(data: Dict[str, object], key: str, default: float = float("nan")) -> float:
    value = data.get(key, default)
    try:
        return float(value)
    except Exception:
        return float(default)


def _safe_int(data: Dict[str, object], key: str, default: int = 0) -> int:
    value = data.get(key, default)
    try:
        return int(value)
    except Exception:
        return int(default)


@dataclass
class PPGStatus:
    packet_count: int
    latest_age_sec: float
    period_sec: float
    systolic_rise_sec: float
    pulse_regularity: float
    valid: bool


class PPGState:
    """Thread-safe holder for latest incoming PPG packet."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest_features: Dict[str, float] = {}
        self._packet_count: int = 0
        self._latest_received_mono: float = 0.0
        self._last_systole_start_mono: float = 0.0
        self._beat_period_sec: float = float("nan")
        self._systolic_rise_sec: float = float("nan")
        self._pulse_regularity: float = float("nan")
        self._valid: bool = False

    def update(self, payload: Dict[str, object], received_mono: float) -> None:
        features_raw = payload.get("features", {})
        features: Dict[str, object]
        if isinstance(features_raw, dict):
            features = features_raw
        else:
            features = {}

        # Also allow flat payload style.
        merged: Dict[str, object] = {}
        merged.update(payload)
        for k, v in features.items():
            merged[k] = v

        with self._lock:
            self._packet_count += 1
            self._latest_received_mono = float(received_mono)

            period_sec = _safe_float(merged, "beat_period_sec")
            systolic_rise_sec = _safe_float(merged, "systolic_rise_sec")
            pulse_regularity = _safe_float(merged, "pulse_regularity")
            valid = bool(_safe_int(merged, "valid", 1))

            if period_sec > 0.2 and period_sec < 3.0:
                self._beat_period_sec = period_sec
            if systolic_rise_sec > 0.02 and systolic_rise_sec < 1.5:
                self._systolic_rise_sec = systolic_rise_sec
            if pulse_regularity == pulse_regularity:
                self._pulse_regularity = pulse_regularity
            self._valid = valid

            device_ms = _safe_float(merged, "device_ms")
            systole_ms = _safe_float(merged, "last_systole_start_ms")
            if device_ms == device_ms and systole_ms == systole_ms and device_ms >= systole_ms:
                delta_sec = max(0.0, (device_ms - systole_ms) / 1000.0)
                self._last_systole_start_mono = float(received_mono - delta_sec)
            elif _safe_int(merged, "beat_start", 0) == 1:
                self._last_systole_start_mono = float(received_mono)

            ppg_map = {
                "ppg_hr_bpm": _safe_float(merged, "hr_bpm"),
                "ppg_acdc_red": _safe_float(merged, "acdc_red"),
                "ppg_acdc_ir": _safe_float(merged, "acdc_ir"),
                "ppg_red_ir_ratio": _safe_float(merged, "red_ir_ratio"),
                "ppg_pulse_amp_var": _safe_float(merged, "pulse_amp_var"),
                "ppg_pulse_width_ms": _safe_float(merged, "pulse_width_ms"),
                "ppg_dicrotic_prom": _safe_float(merged, "dicrotic_prom"),
                "ppg_entropy": _safe_float(merged, "entropy"),
                "ppg_beat_var": _safe_float(merged, "beat_var"),
                "ppg_spectral_ratio": _safe_float(merged, "spectral_ratio"),
                "ppg_morph_dist": _safe_float(merged, "morph_dist"),
                "ppg_hosi": _safe_float(merged, "hosi"),
                "ppg_beat_period_sec": self._beat_period_sec,
                "ppg_systolic_rise_sec": self._systolic_rise_sec,
                "ppg_pulse_regularity": self._pulse_regularity,
                "ppg_valid": float(1.0 if self._valid else 0.0),
            }
            self._latest_features = ppg_map

    def latest_features(self, max_age_sec: float = 6.0) -> Dict[str, float]:
        with self._lock:
            if self._latest_received_mono <= 0.0:
                return {}
            age = time.perf_counter() - self._latest_received_mono
            if age > float(max_age_sec):
                return {}
            return dict(self._latest_features)

    def status(self) -> PPGStatus:
        with self._lock:
            age = (time.perf_counter() - self._latest_received_mono) if self._latest_received_mono > 0.0 else float("inf")
            return PPGStatus(
                packet_count=self._packet_count,
                latest_age_sec=float(age),
                period_sec=float(self._beat_period_sec),
                systolic_rise_sec=float(self._systolic_rise_sec),
                pulse_regularity=float(self._pulse_regularity),
                valid=bool(self._valid),
            )

    def is_systolic_now(self, now_mono: Optional[float] = None, max_age_sec: float = 6.0) -> bool:
        now = float(time.perf_counter() if now_mono is None else now_mono)
        with self._lock:
            if self._latest_received_mono <= 0.0:
                return True
            if now - self._latest_received_mono > float(max_age_sec):
                return True
            period = self._beat_period_sec
            if not (period > 0.2 and period < 3.0):
                return True

            anchor = self._last_systole_start_mono
            if anchor <= 0.0:
                return True

            rise = self._systolic_rise_sec
            if not (rise > 0.02 and rise < 1.5):
                rise = 0.35 * period
            rise = min(rise, 0.8 * period)

            phase = (now - anchor) % period
            return bool(phase <= rise)


class PPGReceiver:
    """Serial receiver for ESP32/MAX30102 summary packets."""

    def __init__(self, port: str, baudrate: int = 115200, timeout_sec: float = 0.2):
        self.state = PPGState()
        self.port = str(port).strip()
        self.baudrate = int(baudrate)
        self.timeout_sec = float(timeout_sec)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._serial_conn = None

    def start(self) -> None:
        if self._thread is not None:
            return
        if serial is None:
            raise RuntimeError("pyserial is required for PPG serial receiver. Install with: pip install pyserial")
        if not self.port:
            raise RuntimeError("PPG serial port is empty. Pass --ppg-serial-port.")
        try:
            self._serial_conn = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout_sec,
            )
        except SerialException as exc:
            raise RuntimeError(f"Failed to open PPG serial port '{self.port}': {exc}") from exc

        # ESP32 typically resets on serial open; discard boot banner/noise.
        time.sleep(1.2)
        try:
            self._serial_conn.reset_input_buffer()
        except Exception:
            pass

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._serial_conn is not None:
            try:
                self._serial_conn.close()
            except Exception:
                pass
            self._serial_conn = None

    @staticmethod
    def _parse_payload_line(line: str) -> Optional[Dict[str, object]]:
        text = line.strip()
        if not text:
            return None
        if text.startswith("PPG_JSON,"):
            text = text[len("PPG_JSON,") :].strip()
        elif text.startswith("PPG_JSON:"):
            text = text[len("PPG_JSON:") :].strip()
        elif not text.startswith("{"):
            i = text.find("{")
            j = text.rfind("}")
            if i < 0 or j <= i:
                return None
            text = text[i : j + 1].strip()

        try:
            payload = json.loads(text)
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        return payload

    def _read_loop(self) -> None:
        while not self._stop_event.is_set():
            conn = self._serial_conn
            if conn is None:
                return
            try:
                raw = conn.readline()
            except SerialException:
                return
            except Exception:
                return
            if not raw:
                continue
            line = raw.decode("utf-8", errors="ignore").strip()
            payload = self._parse_payload_line(line)
            if payload is not None:
                self.state.update(payload, received_mono=time.perf_counter())

    def latest_features(self, max_age_sec: float = 6.0) -> Dict[str, float]:
        return self.state.latest_features(max_age_sec=max_age_sec)

    def is_systolic_now(self, now_mono: Optional[float] = None, max_age_sec: float = 6.0) -> bool:
        return self.state.is_systolic_now(now_mono=now_mono, max_age_sec=max_age_sec)

    def status(self) -> PPGStatus:
        return self.state.status()
