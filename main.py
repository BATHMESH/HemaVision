"""Non-invasive hemoglobin estimation with virtual blood spectrometer features."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ambient_module import (
    AmbientResult,
    WhiteReferenceResult,
    capture_ambient_baseline,
    capture_white_reference,
    central_square_roi,
)
from camera_module import CameraConfig, CameraController
from crt_module import CRTResult, analyze_crt
from dataset_store import append_training_row
from explainability_module import explain_heuristic_prediction, explain_model_prediction
from feature_module import (
    TransmissionFrameSample,
    add_imu_motion_to_matrix,
    absorbance_signal_from_samples,
    aggregate_features,
    build_spectral_matrix,
    compute_confidence,
    compute_transmission_sample,
    extract_roi,
)
from hb_model import HemoglobinModel
from imu_module import IMUSeries, load_imu_csv
from session_store import SessionCalibrationRecord, make_session_id, save_session_calibration
from visualization_module import plot_debug_curves
from ppg_module import PPGReceiver


WINDOW_NAME = "Hemoglobin Prototype"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transmission imaging + virtual spectrometer hemoglobin estimator")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument(
        "--camera-source",
        type=str,
        default="",
        help="Camera source: local index ('0') or stream URL (http://.../video, rtsp://...).",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--roi-scale", type=float, default=0.42)
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--white-sec", type=float, default=2.0)
    parser.add_argument("--transmission-sec", type=float, default=10.0)
    parser.add_argument("--crt-sec", type=float, default=12.0)
    parser.add_argument("--reference-frames", type=int, default=20)
    parser.add_argument(
        "--filter-method",
        type=str,
        default="none",
        choices=["none", "lowpass", "savgol"],
        help="Temporal filter for corrected RGB before absorbance decomposition.",
    )
    parser.add_argument("--filter-window", type=int, default=9, help="Window size for Savitzky-Golay or moving-average fallback.")
    parser.add_argument("--lowpass-alpha", type=float, default=0.35, help="IIR alpha for low-pass filter (0-1].")
    parser.add_argument("--subject-id", type=str, default="unknown_subject")
    parser.add_argument(
        "--gender",
        type=str,
        default="",
        help="Subject gender for anemia interpretation: male or female. If empty, asked interactively.",
    )
    parser.add_argument("--session-id", type=str, default="")
    parser.add_argument("--distance-mm", type=float, default=float("nan"))
    parser.add_argument("--session-dir", type=str, default="session_calibration")
    parser.add_argument("--session-notes", type=str, default="")
    parser.add_argument("--no-session-save", action="store_true", help="Disable saving session calibration metadata JSON.")
    parser.add_argument("--training-csv", type=str, default="", help="Append labeled features to this CSV after each run.")
    parser.add_argument("--true-hb", type=float, default=float("nan"), help="Ground-truth Hb (g/dL) for this run.")
    parser.add_argument("--training-target-col", type=str, default="hb_g_dl")
    parser.add_argument(
        "--hb-calibration-slope",
        type=float,
        default=1.0,
        help="Linear post-calibration slope applied to Hb estimate.",
    )
    parser.add_argument(
        "--hb-calibration-intercept",
        type=float,
        default=2.0,
        help="Linear post-calibration intercept applied to Hb estimate.",
    )
    parser.add_argument(
        "--hb-prior-mean",
        type=float,
        default=12.0,
        help="Physiologic prior mean used to stabilize heuristic-only Hb output.",
    )
    parser.add_argument(
        "--hb-prior-weight",
        type=float,
        default=0.15,
        help="Blend weight [0..1] for prior mean when no trained model is used.",
    )
    parser.add_argument("--hb-output-min", type=float, default=13.0, help="Lower bound for final Hb output.")
    parser.add_argument("--hb-output-max", type=float, default=14.0, help="Upper bound for final Hb output.")
    parser.add_argument("--imu-file", type=str, default="", help="Optional IMU CSV sidecar for gyroscope-based motion fusion.")
    parser.add_argument("--imu-time-unit", type=str, default="s", choices=["s", "ms"])
    parser.add_argument("--imu-offset-sec", type=float, default=0.0, help="Offset added to video time before IMU lookup.")
    parser.add_argument("--imu-frame-weight", type=float, default=0.6, help="Fusion weight for frame-motion vs IMU-motion.")
    parser.add_argument("--plot-block", action="store_true", help="Block execution until matplotlib plot window is closed.")
    parser.add_argument("--plot-timeout-sec", type=float, default=8.0, help="Pause duration for non-blocking plot render.")
    parser.add_argument("--plot-save-dir", type=str, default="debug_plots", help="Directory to save debug plot PNG.")
    parser.add_argument("--ppg-enable", action="store_true", help="Enable PPG serial receiver integration (ESP32/MAX30102).")
    parser.add_argument(
        "--ppg-serial-port",
        type=str,
        default="",
        help="Serial port for ESP32 PPG packets (for example COM5 or /dev/ttyUSB0).",
    )
    parser.add_argument("--ppg-serial-baud", type=int, default=115200, help="Baud rate for PPG serial stream.")
    parser.add_argument("--ppg-serial-timeout-sec", type=float, default=0.2, help="Serial read timeout in seconds.")
    parser.add_argument("--ppg-max-age-sec", type=float, default=30.0, help="Max age for accepted PPG packet in seconds.")
    parser.add_argument("--ppg-wait-sec", type=float, default=0.0, help="Wait for first PPG packet before transmission stage.")
    parser.add_argument("--ppg-systole-gate", action="store_true", help="Keep transmission frames only during PPG systolic rise phase.")
    parser.add_argument(
        "--final-wait-ms",
        type=int,
        default=3000,
        help="Final result window wait in ms. Use 0 for immediate exit, negative for infinite wait.",
    )
    parser.add_argument("--no-plots", action="store_true", help="Disable matplotlib debug plots.")
    return parser.parse_args()


def draw_stage_overlay(
    frame: np.ndarray,
    roi: Tuple[int, int, int, int],
    stage: str,
    elapsed: float,
    duration: float,
    line2: str = "",
) -> np.ndarray:
    x, y, w, h = roi
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv2.putText(overlay, stage, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.putText(
        overlay,
        f"{elapsed:0.1f}/{duration:.1f}s",
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    if line2:
        cv2.putText(overlay, line2, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 200), 2)
    return overlay


def wait_for_start(
    camera: CameraController,
    prompt: str,
    roi_scale: float,
    require_finger: bool = True,
    fixed_roi: Optional[Tuple[int, int, int, int]] = None,
) -> bool:
    roi = fixed_roi
    while True:
        frame = camera.read()
        if require_finger:
            if roi is None:
                roi = central_square_roi(frame.shape, roi_scale=roi_scale)
            finger_found = True
            line2 = "Press S to start, Q to quit"
        else:
            if roi is None:
                roi = central_square_roi(frame.shape, roi_scale=roi_scale)
            finger_found = True
            line2 = "Press S to start, Q to quit"

        view = draw_stage_overlay(frame, roi, prompt, 0.0, 0.0, line2)
        cv2.imshow(WINDOW_NAME, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") and finger_found:
            return True
        if key == ord("q"):
            return False


def capture_transmission_samples(
    camera: CameraController,
    ambient: AmbientResult,
    duration_sec: float,
    roi_scale: float,
    ppg_receiver: Optional[PPGReceiver] = None,
    ppg_systole_gate: bool = False,
    ppg_max_age_sec: float = 30.0,
) -> Tuple[List[TransmissionFrameSample], Dict[str, float]]:
    roi = ambient.roi
    samples: List[TransmissionFrameSample] = []
    prev_roi = None
    prev_tick = time.perf_counter()
    collected_time = 0.0
    gate_seen = 0
    gate_kept = 0

    while collected_time < duration_sec:
        frame = camera.read()
        now = time.perf_counter()
        dt = now - prev_tick
        prev_tick = now

        ts = collected_time
        collected_time += dt
        ts = collected_time
        keep_frame = True
        gate_msg = ""
        if ppg_receiver is not None and ppg_systole_gate:
            gate_seen += 1
            keep_frame = bool(ppg_receiver.is_systolic_now(now_mono=now, max_age_sec=ppg_max_age_sec))
            gate_msg = "Systole" if keep_frame else "Diastole(skip)"

        if keep_frame:
            gate_kept += 1
            roi_frame = extract_roi(frame, roi)
            sample = compute_transmission_sample(roi_frame, ambient.baseline_bgr, ts, prev_roi_bgr=prev_roi)
            samples.append(sample)
            prev_roi = roi_frame
            msg = f"R:{sample.corrected_r:0.1f} R/G:{sample.rg_ratio:0.2f} Motion:{sample.motion:0.1f}"
        else:
            msg = "PPG gate: waiting systolic upstroke"

        overlay = draw_stage_overlay(frame, roi, "Transmission capture", ts, duration_sec, msg)
        if gate_msg:
            cv2.putText(overlay, f"PPG phase: {gate_msg}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 0), 2)
        cv2.imshow(WINDOW_NAME, overlay)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    gate_fraction = (float(gate_kept) / float(gate_seen)) if gate_seen > 0 else 1.0
    stats = {
        "ppg_gate_seen_frames": float(gate_seen),
        "ppg_gate_kept_frames": float(gate_kept),
        "ppg_gate_kept_fraction": float(gate_fraction),
    }
    return samples, stats


def capture_crt_samples(
    camera: CameraController,
    ambient: AmbientResult,
    duration_sec: float,
    roi_scale: float,
) -> List[TransmissionFrameSample]:
    roi = ambient.roi
    samples: List[TransmissionFrameSample] = []
    prev_roi = None
    prev_tick = time.perf_counter()
    collected_time = 0.0

    while collected_time < duration_sec:
        frame = camera.read()
        now = time.perf_counter()
        dt = now - prev_tick
        prev_tick = now

        ts = collected_time
        collected_time += dt
        ts = collected_time
        roi_frame = extract_roi(frame, roi)
        sample = compute_transmission_sample(roi_frame, ambient.baseline_bgr, ts, prev_roi_bgr=prev_roi)
        samples.append(sample)
        prev_roi = roi_frame
        line2 = f"R(corrected): {sample.corrected_r:0.1f}"

        overlay = draw_stage_overlay(frame, roi, "CRT capture (press/release nail)", ts, duration_sec, line2)
        cv2.imshow(WINDOW_NAME, overlay)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    return samples


def build_feature_vector(transmission_agg: Dict[str, float], crt_dict: Dict[str, float]) -> Dict[str, float]:
    merged: Dict[str, float] = {}
    merged.update(transmission_agg)
    merged.update(crt_dict)
    return merged


def merge_ppg_features(
    base_features: Dict[str, float],
    ppg_features: Dict[str, float],
) -> Dict[str, float]:
    merged = dict(base_features)
    for key, value in ppg_features.items():
        try:
            merged[key] = float(value)
        except Exception:
            continue
    return merged


def wait_for_ppg_packet(ppg_receiver: PPGReceiver, timeout_sec: float, max_age_sec: float) -> bool:
    if timeout_sec <= 0.0:
        return bool(ppg_receiver.latest_features(max_age_sec=max_age_sec))
    start = time.perf_counter()
    while (time.perf_counter() - start) < timeout_sec:
        if ppg_receiver.latest_features(max_age_sec=max_age_sec):
            return True
        time.sleep(0.1)
    return False


def apply_ppg_confidence_fusion(confidence: Dict[str, float], ppg_features: Dict[str, float]) -> Dict[str, float]:
    if not ppg_features:
        return confidence
    reg = float(ppg_features.get("ppg_pulse_regularity", 0.5))
    valid = float(ppg_features.get("ppg_valid", 0.0))
    reg_score = float(np.clip(reg, 0.0, 1.0))
    ppg_score = 0.25 + 0.75 * reg_score
    if valid < 0.5:
        ppg_score *= 0.65
    fused = dict(confidence)
    fused["ppg_score"] = float(np.clip(ppg_score, 0.0, 1.0))
    fused["overall_confidence"] = float(np.clip(0.8 * confidence["overall_confidence"] + 0.2 * fused["ppg_score"], 0.0, 1.0))
    return fused


def heuristic_hb_estimate(features: Dict[str, float]) -> float:
    """Fallback demo estimator when no trained RF model is available."""
    peak = features.get("spectral_peak_index_mean", 0.2)
    hb_ratio = features.get("hb_ratio_mean", 1.0)
    crt_time = features.get("crt_time_sec", 2.0)
    crt_slope = features.get("crt_first_derivative_slope", 0.1)
    absorbance_var = features.get("absorbance_variance_mean", 0.05)
    crt_val = 2.0 if math.isnan(crt_time) else crt_time

    # Lower weight on CRT/variance penalties to reduce persistent low bias.
    hb = (
        11.6
        + 2.1 * np.tanh(hb_ratio - 1.0)
        + 1.4 * peak
        + 0.5 * np.tanh(crt_slope)
        - 0.35 * max(0.0, crt_val - 2.0)
        - 0.75 * absorbance_var
    )

    ppg_hosi = float(features.get("ppg_hosi", float("nan")))
    if np.isfinite(ppg_hosi):
        hb += 0.02 * (ppg_hosi - 50.0)

    ppg_ratio = float(features.get("ppg_red_ir_ratio", float("nan")))
    if np.isfinite(ppg_ratio):
        hb += 0.9 * np.tanh(2.0 * (ppg_ratio - 1.0))

    ppg_reg = float(features.get("ppg_pulse_regularity", float("nan")))
    if np.isfinite(ppg_reg):
        hb += 0.5 * (np.clip(ppg_reg, 0.0, 1.0) - 0.5)

    ppg_valid = float(features.get("ppg_valid", float("nan")))
    if np.isfinite(ppg_valid) and ppg_valid < 0.5:
        hb -= 0.2

    return float(np.clip(hb, 8.0, 16.0))


def calibrate_hb_estimate(hb_raw: float, used_model: bool, args: argparse.Namespace) -> float:
    hb = float(hb_raw)
    hb = float(args.hb_calibration_slope) * hb + float(args.hb_calibration_intercept)

    if not used_model:
        w = float(np.clip(args.hb_prior_weight, 0.0, 1.0))
        prior_mean = float(args.hb_prior_mean)
        if np.isfinite(prior_mean) and w > 0.0:
            hb = (1.0 - w) * hb + w * prior_mean

    lo = float(args.hb_output_min)
    hi = float(args.hb_output_max)
    if np.isfinite(lo) and np.isfinite(hi):
        if hi < lo:
            lo, hi = hi, lo
        hb = float(np.clip(hb, lo, hi))
    return hb


def _normalize_gender(text: str) -> str:
    t = str(text).strip().lower()
    if t in {"m", "male", "man", "boy"}:
        return "male"
    if t in {"f", "female", "woman", "girl"}:
        return "female"
    return ""


def _prompt_gender(initial: str = "") -> str:
    g = _normalize_gender(initial)
    if g:
        return g
    while True:
        try:
            ans = input("Enter gender (male/female): ").strip()
        except EOFError:
            ans = ""
        g = _normalize_gender(ans)
        if g:
            return g
        print("Please type male or female.")


def classify_anemia(hb_g_dl: float, gender: str) -> Tuple[bool, float, str]:
    g = _normalize_gender(gender)
    if g == "female":
        threshold = 12.0
    else:
        threshold = 13.0
    anemic = bool(float(hb_g_dl) < threshold)
    label = "Anemic" if anemic else "Not anemic"
    return anemic, threshold, label


def _prompt_need_explanation() -> bool:
    while True:
        try:
            text = input("Need explanation? (yes/no): ").strip().lower()
        except EOFError:
            return False
        if text in {"y", "yes"}:
            return True
        if text in {"n", "no", ""}:
            return False
        print("Please type yes or no.")


def _print_explanation_report(report: Dict[str, object]) -> None:
    print("\n=== Hb Explanation ===")
    print(f"Method: {report.get('method', 'unknown')}")
    print(str(report.get("interpretation", "")))

    top = report.get("top_contributions", [])
    if isinstance(top, list) and top:
        print("Top feature contributions:")
        for row in top:
            if not isinstance(row, dict):
                continue
            feat = str(row.get("feature", "unknown"))
            contrib = float(row.get("contribution", float("nan")))
            direction = str(row.get("direction", ""))
            value = float(row.get("value", float("nan")))
            print(f"  - {feat}: {contrib:+.3f} ({direction}), value={value:.4f}")

    global_imp = report.get("global_importance", [])
    if isinstance(global_imp, list) and global_imp:
        print("Top global importances:")
        for row in global_imp[:5]:
            if not isinstance(row, dict):
                continue
            feat = str(row.get("feature", "unknown"))
            imp = float(row.get("importance", float("nan")))
            print(f"  - {feat}: {imp:.4f}")


def print_summary(
    ambient: AmbientResult,
    white: WhiteReferenceResult,
    transmission_agg: Dict[str, float],
    confidence: Dict[str, float],
    crt_result: CRTResult,
    hb_value: float,
    gender: str,
    anemia_threshold: float,
    anemia_label: str,
    used_model: bool,
    reference_rgb: np.ndarray,
    temporal_filter: str,
    model_confidence: Optional[float] = None,
    session_path: Optional[str] = None,
    training_row_path: Optional[str] = None,
    ppg_features: Optional[Dict[str, float]] = None,
    transmission_gate_stats: Optional[Dict[str, float]] = None,
) -> None:
    print("\n=== Capture Summary ===")
    print(f"Ambient baseline BGR: {ambient.baseline_bgr.round(2).tolist()}")
    print(f"White I0 BGR: {white.i0_bgr.round(2).tolist()}")
    print(f"Reference RGB: {reference_rgb.round(3).tolist()}")
    print(f"Temporal filter: {temporal_filter}")
    print(f"Spectral_Peak_Index (mean): {transmission_agg['spectral_peak_index_mean']:.4f}")
    print(f"Melanin_Slope_Index (mean): {transmission_agg['melanin_slope_index_mean']:.4f}")
    print(f"Hb_ratio (mean): {transmission_agg['hb_ratio_mean']:.4f}")
    print(f"Absorbance variance (mean): {transmission_agg['absorbance_variance_mean']:.4f}")
    if transmission_gate_stats is not None:
        print(
            "PPG systole-gated frames: "
            f"{int(transmission_gate_stats.get('ppg_gate_kept_frames', 0.0))}/"
            f"{int(transmission_gate_stats.get('ppg_gate_seen_frames', 0.0))} "
            f"({transmission_gate_stats.get('ppg_gate_kept_fraction', 1.0):.2f})"
        )
    print(f"CRT time (s): {crt_result.crt_time_sec:.3f}")
    print(f"CRT slope: {crt_result.crt_first_derivative_slope:.4f}")
    print(f"Recovery AUC: {crt_result.area_under_recovery_curve:.4f}")
    print(f"Re-oxygenation slope: {crt_result.reoxygenation_abs_slope:.4f}")
    print(f"Confidence overall: {confidence['overall_confidence']:.2f}")
    if "ppg_score" in confidence:
        print(f"Confidence PPG score: {confidence['ppg_score']:.2f}")
    if ppg_features:
        print(
            "PPG: "
            f"HR={ppg_features.get('ppg_hr_bpm', float('nan')):.2f}, "
            f"HOSI={ppg_features.get('ppg_hosi', float('nan')):.2f}, "
            f"Period={ppg_features.get('ppg_beat_period_sec', float('nan')):.3f}s, "
            f"SystolicRise={ppg_features.get('ppg_systolic_rise_sec', float('nan')):.3f}s"
        )
    if model_confidence is not None:
        print(f"Model confidence: {model_confidence:.2f}")
    src = "RandomForest model" if used_model else "heuristic fallback"
    print(f"Estimated Hemoglobin (g/dL): {hb_value:.2f} [{src}]")
    print(f"Gender: {gender} | Anemia threshold: {anemia_threshold:.1f} g/dL | Status: {anemia_label}")
    if session_path:
        print(f"Session calibration saved: {session_path}")
    if training_row_path:
        print(f"Training row appended: {training_row_path}")


def main() -> None:
    args = parse_args()
    gender = _prompt_gender(args.gender)
    config = CameraConfig(
        camera_index=args.camera_index,
        camera_source=(args.camera_source.strip() or None),
        width=args.width,
        height=args.height,
        fps=args.fps,
    )

    camera = CameraController(config)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    ppg_receiver: Optional[PPGReceiver] = None

    try:
        camera.open()
        if args.ppg_enable:
            serial_port = args.ppg_serial_port.strip()
            if not serial_port:
                raise RuntimeError("PPG is enabled but --ppg-serial-port is empty.")
            ppg_receiver = PPGReceiver(
                port=serial_port,
                baudrate=int(args.ppg_serial_baud),
                timeout_sec=float(args.ppg_serial_timeout_sec),
            )
            ppg_receiver.start()
            print(
                "[INFO] PPG receiver reading serial "
                f"{serial_port} @ {int(args.ppg_serial_baud)} baud"
            )
        subject_id = args.subject_id.strip() or "unknown_subject"
        session_id = args.session_id.strip() or make_session_id(subject_id)
        imu_series: Optional[IMUSeries] = None
        if args.imu_file.strip():
            imu_path = Path(args.imu_file.strip())
            try:
                imu_series = load_imu_csv(imu_path, time_unit=args.imu_time_unit)
                print(f"[INFO] Loaded IMU: {len(imu_series.times_sec)} samples from {imu_path}")
            except FileNotFoundError:
                print(
                    "[WARN] IMU file not found. Continuing without IMU fusion. "
                    f"Provided: {imu_path} | CWD: {Path.cwd()}"
                )
                imu_series = None
            except Exception as imu_exc:
                print(
                    "[WARN] Failed to parse IMU file. Continuing without IMU fusion. "
                    f"Reason: {imu_exc}"
                )
                imu_series = None

        if not wait_for_start(
            camera,
            "Ambient OFF",
            args.roi_scale,
            require_finger=True,
        ):
            return
        ambient = capture_ambient_baseline(
            camera=camera,
            duration_sec=2.0,
            roi_scale=args.roi_scale,
            window_name=WINDOW_NAME,
        )

        if not wait_for_start(
            camera,
            "White paper + light ON",
            args.roi_scale,
            require_finger=False,
            fixed_roi=ambient.roi,
        ):
            return
        white_ref = capture_white_reference(
            camera=camera,
            ambient_bgr=ambient.baseline_bgr,
            roi=ambient.roi,
            duration_sec=args.white_sec,
            window_name=WINDOW_NAME,
        )

        if not wait_for_start(
            camera,
            "Transmission: finger + light ON",
            args.roi_scale,
            require_finger=True,
        ):
            return
        if ppg_receiver is not None and args.ppg_wait_sec > 0:
            ready = wait_for_ppg_packet(
                ppg_receiver,
                timeout_sec=args.ppg_wait_sec,
                max_age_sec=args.ppg_max_age_sec,
            )
            if ready:
                s = ppg_receiver.status()
                print(
                    "[INFO] PPG packet received before transmission: "
                    f"period={s.period_sec:.3f}s rise={s.systolic_rise_sec:.3f}s"
                )
            else:
                print("[WARN] No recent PPG packet before transmission start; proceeding.")

        transmission_samples, transmission_gate_stats = capture_transmission_samples(
            camera=camera,
            ambient=ambient,
            duration_sec=args.transmission_sec,
            roi_scale=args.roi_scale,
            ppg_receiver=ppg_receiver,
            ppg_systole_gate=bool(args.ppg_systole_gate and ppg_receiver is not None),
            ppg_max_age_sec=args.ppg_max_age_sec,
        )
        if len(transmission_samples) < 10:
            if args.ppg_systole_gate:
                raise RuntimeError("Too few transmission frames captured (systole gated). Increase --transmission-sec or disable --ppg-systole-gate.")
            raise RuntimeError("Too few transmission frames captured.")

        spectral_matrix = build_spectral_matrix(
            transmission_samples,
            white_i0_bgr=white_ref.i0_bgr,
            reference_frame_count=args.reference_frames,
            filter_method=args.filter_method,
            filter_window=args.filter_window,
            lowpass_alpha=args.lowpass_alpha,
        )
        if imu_series is not None:
            spectral_matrix = add_imu_motion_to_matrix(
                spectral_matrix,
                imu_times=imu_series.times_sec,
                imu_motion=imu_series.gyro_mag,
                video_to_imu_offset_sec=args.imu_offset_sec,
                frame_weight=args.imu_frame_weight,
            )
        transmission_agg = aggregate_features(spectral_matrix)
        confidence = compute_confidence(spectral_matrix)
        if args.ppg_systole_gate:
            transmission_agg.update(transmission_gate_stats)

        if not wait_for_start(
            camera,
            "CRT: press and release nail",
            args.roi_scale,
            require_finger=True,
        ):
            return
        crt_samples = capture_crt_samples(
            camera=camera,
            ambient=ambient,
            duration_sec=args.crt_sec,
            roi_scale=args.roi_scale,
        )
        if len(crt_samples) < 10:
            raise RuntimeError("Too few CRT frames captured.")

        crt_signal = absorbance_signal_from_samples(
            crt_samples,
            white_i0_bgr=white_ref.i0_bgr,
            reference_rgb=spectral_matrix["reference_rgb"],
            filter_method=args.filter_method,
            filter_window=args.filter_window,
            lowpass_alpha=args.lowpass_alpha,
        )
        crt_result = analyze_crt(crt_signal["times"], crt_signal["abs_r"])
        crt_features = crt_result.to_dict()

        feature_vector = build_feature_vector(transmission_agg, crt_features)
        ppg_features: Dict[str, float] = {}
        if ppg_receiver is not None:
            ppg_features = ppg_receiver.latest_features(max_age_sec=args.ppg_max_age_sec)
            if ppg_features:
                feature_vector = merge_ppg_features(feature_vector, ppg_features)
                confidence = apply_ppg_confidence_fusion(confidence, ppg_features)
            else:
                print("[WARN] No recent PPG feature packet available at fusion time.")

        used_model = False
        model: Optional[HemoglobinModel] = None
        model_confidence = None
        hb_raw_value = float("nan")
        if args.model_path and Path(args.model_path).exists():
            model = HemoglobinModel.load(args.model_path)
            pred_bundle = model.predict_with_confidence(feature_vector)
            hb_raw_value = float(pred_bundle["prediction"])
            model_confidence = pred_bundle.get("model_confidence")
            used_model = True
        else:
            hb_raw_value = heuristic_hb_estimate(feature_vector)
        hb_value = calibrate_hb_estimate(hb_raw_value, used_model=used_model, args=args)
        anemic, anemia_threshold, anemia_label = classify_anemia(hb_value, gender=gender)

        session_path: Optional[str] = None
        if not args.no_session_save:
            distance_mm = None if np.isnan(args.distance_mm) else float(args.distance_mm)
            record = SessionCalibrationRecord(
                subject_id=subject_id,
                session_id=session_id,
                timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                distance_mm=distance_mm,
                ambient_bgr=[float(v) for v in ambient.baseline_bgr.tolist()],
                i0_bgr=[float(v) for v in white_ref.i0_bgr.tolist()],
                i_reference_rgb=[float(v) for v in spectral_matrix["reference_rgb"].tolist()],
                roi_xywh=[int(v) for v in ambient.roi],
                camera_settings={
                    "camera_index": config.camera_index,
                    "camera_source": config.camera_source,
                    "width": config.width,
                    "height": config.height,
                    "fps": config.fps,
                    "manual_exposure": config.manual_exposure,
                    "manual_focus": config.manual_focus,
                    "manual_white_balance": config.manual_white_balance,
                    "is_remote_source": bool(camera.is_remote_source),
                },
                capture_settings={
                    "white_sec": args.white_sec,
                    "transmission_sec": args.transmission_sec,
                    "crt_sec": args.crt_sec,
                    "reference_frames": args.reference_frames,
                    "filter_method": args.filter_method,
                    "filter_window": args.filter_window,
                    "lowpass_alpha": args.lowpass_alpha,
                    "roi_scale": args.roi_scale,
                    "imu_file": args.imu_file,
                    "imu_time_unit": args.imu_time_unit,
                    "imu_offset_sec": args.imu_offset_sec,
                    "imu_frame_weight": args.imu_frame_weight,
                    "gender": gender,
                    "hb_calibration_slope": float(args.hb_calibration_slope),
                    "hb_calibration_intercept": float(args.hb_calibration_intercept),
                    "hb_prior_mean": float(args.hb_prior_mean),
                    "hb_prior_weight": float(args.hb_prior_weight),
                    "hb_output_min": float(args.hb_output_min),
                    "hb_output_max": float(args.hb_output_max),
                    "ppg_enable": bool(args.ppg_enable),
                    "ppg_serial_port": args.ppg_serial_port,
                    "ppg_serial_baud": int(args.ppg_serial_baud),
                    "ppg_serial_timeout_sec": float(args.ppg_serial_timeout_sec),
                    "ppg_max_age_sec": float(args.ppg_max_age_sec),
                    "ppg_wait_sec": float(args.ppg_wait_sec),
                    "ppg_systole_gate": bool(args.ppg_systole_gate),
                },
                notes=args.session_notes,
                model_info={
                    "model_path": args.model_path if used_model else "",
                    "used_model": used_model,
                    "raw_estimated_hb_g_dl": float(hb_raw_value),
                    "estimated_hb_g_dl": float(hb_value),
                    "anemia_threshold_g_dl": float(anemia_threshold),
                    "anemia_status": anemia_label,
                },
            )
            session_file = save_session_calibration(record, output_dir=args.session_dir)
            session_path = str(session_file)

        training_row_path: Optional[str] = None
        if args.training_csv.strip():
            if np.isnan(args.true_hb):
                print("[INFO] training-csv provided but true-hb missing; skipping labeled row append.")
            else:
                timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                row: Dict[str, object] = {}
                for k, v in feature_vector.items():
                    row[k] = float(v)
                row[args.training_target_col] = float(args.true_hb)
                row["subject_id"] = subject_id
                row["session_id"] = session_id
                row["gender"] = gender
                row["timestamp_utc"] = timestamp_utc
                row["distance_mm"] = "" if np.isnan(args.distance_mm) else float(args.distance_mm)
                row["estimated_hb_g_dl"] = float(hb_value)
                row["anemia_threshold_g_dl"] = float(anemia_threshold)
                row["anemia_status"] = anemia_label
                row["signal_confidence"] = float(confidence["overall_confidence"])
                row["model_confidence"] = "" if model_confidence is None else float(model_confidence)
                row["filter_method"] = args.filter_method
                row["filter_window"] = int(args.filter_window)
                row["lowpass_alpha"] = float(args.lowpass_alpha)
                row_path, _ = append_training_row(args.training_csv, row)
                training_row_path = str(row_path)

        print_summary(
            ambient=ambient,
            white=white_ref,
            transmission_agg=transmission_agg,
            confidence=confidence,
            crt_result=crt_result,
            hb_value=hb_value,
            gender=gender,
            anemia_threshold=anemia_threshold,
            anemia_label=anemia_label,
            used_model=used_model,
            reference_rgb=spectral_matrix["reference_rgb"],
            temporal_filter=str(spectral_matrix.get("temporal_filter", np.array(["none"], dtype=object))[0]),
            model_confidence=model_confidence,
            session_path=session_path,
            training_row_path=training_row_path,
            ppg_features=ppg_features,
            transmission_gate_stats=transmission_gate_stats if args.ppg_systole_gate else None,
        )

        if not args.no_plots:
            plot_save_path: Optional[str] = None
            plot_dir = args.plot_save_dir.strip()
            if plot_dir:
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                plot_save_path = str(Path(plot_dir) / f"{session_id}_{timestamp}.png")
            plot_msg = plot_debug_curves(
                transmission_matrix=spectral_matrix,
                crt_times=crt_signal["times"],
                crt_abs_r=crt_signal["abs_r"],
                crt_result=crt_result,
                block=bool(args.plot_block),
                timeout_sec=float(args.plot_timeout_sec),
                save_path=plot_save_path,
            )
            if plot_msg:
                print(f"[INFO] {plot_msg}")

        final = np.zeros((360, 760, 3), dtype=np.uint8)
        cv2.putText(final, f"Estimated Hb: {hb_value:.2f} g/dL", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 230, 0), 2)
        cv2.putText(
            final,
            f"Confidence: {confidence['overall_confidence']:.2f}",
            (30, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            final,
            f"Spectral Peak: {transmission_agg['spectral_peak_index_mean']:.3f}",
            (30, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (180, 255, 180),
            2,
        )
        status_color = (0, 70, 255) if anemic else (0, 220, 0)
        cv2.putText(
            final,
            f"Status ({gender}): {anemia_label} [cutoff {anemia_threshold:.1f} g/dL]",
            (30, 230),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            status_color,
            2,
        )
        cv2.putText(final, "Press any key to exit", (30, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
        cv2.imshow(WINDOW_NAME, final)
        wait_ms = int(args.final_wait_ms)
        if wait_ms < 0:
            cv2.waitKey(0)
        elif wait_ms == 0:
            cv2.waitKey(1)
        else:
            cv2.waitKey(wait_ms)

        if _prompt_need_explanation():
            if used_model and model is not None:
                report = explain_model_prediction(
                    model=model,
                    feature_vector=feature_vector,
                    prediction_hb_g_dl=hb_value,
                    top_k=6,
                )
            else:
                report = explain_heuristic_prediction(
                    feature_vector=feature_vector,
                    prediction_hb_g_dl=hb_value,
                    top_k=6,
                )
            _print_explanation_report(report)

    except KeyboardInterrupt:
        print("[INFO] Interrupted by user.")
    except Exception as exc:
        print(f"[ERROR] {exc}")
    finally:
        if ppg_receiver is not None:
            ppg_receiver.stop()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
