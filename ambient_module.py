"""Ambient baseline capture and fingertip ROI detection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from camera_module import CameraController

EPS = 1e-6


@dataclass
class AmbientResult:
    baseline_bgr: np.ndarray
    roi: Tuple[int, int, int, int]
    frame_count: int


@dataclass
class WhiteReferenceResult:
    i0_bgr: np.ndarray
    roi: Tuple[int, int, int, int]
    frame_count: int


def central_square_roi(frame_shape: Tuple[int, int, int], roi_scale: float = 0.42) -> Tuple[int, int, int, int]:
    """Return (x, y, w, h) for a centered square ROI."""
    h, w = frame_shape[:2]
    side = int(min(h, w) * roi_scale)
    x = (w - side) // 2
    y = (h - side) // 2
    return x, y, side, side


def _clamp_square_roi(cx: float, cy: float, side: int, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
    side = int(np.clip(side, 24, min(frame_w, frame_h)))
    x = int(round(cx - side / 2.0))
    y = int(round(cy - side / 2.0))
    x = int(np.clip(x, 0, frame_w - side))
    y = int(np.clip(y, 0, frame_h - side))
    return x, y, side, side


def _roi_center(roi: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x, y, w, h = roi
    return float(x + w / 2.0), float(y + h / 2.0)


def _expanded_window(
    roi: Optional[Tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
    scale: float = 2.8,
) -> Optional[Tuple[int, int, int, int]]:
    if roi is None:
        return None
    cx, cy = _roi_center(roi)
    side = max(roi[2], roi[3])
    win = int(np.clip(side * scale, side + 20, min(frame_w, frame_h)))
    x = int(np.clip(round(cx - win / 2.0), 0, frame_w - win))
    y = int(np.clip(round(cy - win / 2.0), 0, frame_h - win))
    return x, y, win, win


def _select_best_contour(
    contours: list[np.ndarray],
    prev_roi: Optional[Tuple[int, int, int, int]],
    min_area: float,
) -> Optional[np.ndarray]:
    if not contours:
        return None
    prev_cx, prev_cy = _roi_center(prev_roi) if prev_roi is not None else (None, None)

    best = None
    best_score = -1e18
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        m = cv2.moments(cnt)
        if abs(m["m00"]) < EPS:
            continue
        cx = float(m["m10"] / m["m00"])
        cy = float(m["m01"] / m["m00"])
        perimeter = max(float(cv2.arcLength(cnt, True)), EPS)
        compactness = float((4.0 * np.pi * area) / (perimeter * perimeter))
        _, _, bw, bh = cv2.boundingRect(cnt)
        rect_area = max(float(bw * bh), EPS)
        extent = float(area / rect_area)
        dist_penalty = 0.0
        if prev_cx is not None and prev_cy is not None:
            dist = float(np.hypot(cx - prev_cx, cy - prev_cy))
            dist_penalty = 1.2 * dist
        # Composite shape/area score makes contour selection more stable.
        score = (1.6 * area) + (2500.0 * compactness) + (1500.0 * extent) - dist_penalty
        if score > best_score:
            best_score = score
            best = cnt
    return best


def _collect_contours(
    mask: np.ndarray,
    prev_roi: Optional[Tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
    local_scale: float = 3.2,
) -> Tuple[list[np.ndarray], list[np.ndarray]]:
    """Return (local_contours, global_contours) with local contours in global coordinates."""
    global_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if prev_roi is None:
        return [], global_contours

    search = _expanded_window(prev_roi, frame_w, frame_h, scale=local_scale)
    if search is None:
        return [], global_contours

    sx, sy, sw, sh = search
    local_mask = mask[sy : sy + sh, sx : sx + sw]
    local_contours, _ = cv2.findContours(local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not local_contours:
        return [], global_contours

    translated: list[np.ndarray] = []
    for cnt in local_contours:
        c2 = cnt.copy()
        c2[:, 0, 0] += sx
        c2[:, 0, 1] += sy
        translated.append(c2)
    return translated, global_contours


def _detect_transmission_hotspot_roi(
    frame: np.ndarray,
    prev_roi: Optional[Tuple[int, int, int, int]],
    fixed_side: Optional[int],
) -> Optional[Tuple[int, int, int, int]]:
    """Detect bright red/orange transmission hotspot when light is ON."""
    frame_h, frame_w = frame.shape[:2]
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    r = blurred[:, :, 2].astype(np.float32)

    # Adaptive thresholding handles device-specific gain and compression.
    red_floor = max(35.0, float(np.percentile(r, 85.0)))
    hue_mask = np.logical_or(h <= 40, h >= 150)
    mask = (
        hue_mask
        & (s >= 55)
        & (v >= 45)
        & (r >= red_floor)
    ).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    min_area = 0.0006 * frame_h * frame_w
    local_contours, global_contours = _collect_contours(
        mask=mask,
        prev_roi=prev_roi,
        frame_w=frame_w,
        frame_h=frame_h,
        local_scale=3.2,
    )
    cnt = _select_best_contour(local_contours, prev_roi, min_area=min_area)
    if cnt is None:
        cnt = _select_best_contour(global_contours, prev_roi, min_area=min_area)
    if cnt is None:
        return None

    m = cv2.moments(cnt)
    cx = float(m["m10"] / (m["m00"] + EPS))
    cy = float(m["m01"] / (m["m00"] + EPS))

    if fixed_side is None:
        area = float(cv2.contourArea(cnt))
        _, _, bw, bh = cv2.boundingRect(cnt)
        base = max(float(bw), float(bh), np.sqrt(max(area, EPS)))
        side = int(np.clip(1.55 * base, 46, int(0.52 * min(frame_h, frame_w))))
    else:
        side = int(fixed_side)
    candidate = _clamp_square_roi(cx, cy, side, frame_w, frame_h)

    if prev_roi is not None:
        pcx, pcy = _roi_center(prev_roi)
        ccx, ccy = _roi_center(candidate)
        jump = float(np.hypot(ccx - pcx, ccy - pcy))
        jump_limit = max(prev_roi[2], prev_roi[3]) * 2.4
        area = float(cv2.contourArea(cnt))
        strong_reacquire = area > (0.004 * frame_h * frame_w)
        if jump > jump_limit and not strong_reacquire:
            return None
    return candidate


def smooth_roi(
    new_roi: Tuple[int, int, int, int],
    prev_roi: Optional[Tuple[int, int, int, int]],
    alpha: float = 0.65,
) -> Tuple[int, int, int, int]:
    """EMA smoothing to reduce ROI jitter from noisy segmentation."""
    if prev_roi is None:
        return new_roi
    x = int(alpha * prev_roi[0] + (1.0 - alpha) * new_roi[0])
    y = int(alpha * prev_roi[1] + (1.0 - alpha) * new_roi[1])
    side = int(alpha * prev_roi[2] + (1.0 - alpha) * new_roi[2])
    return x, y, side, side


def detect_fingertip_roi(
    frame: np.ndarray,
    prev_roi: Optional[Tuple[int, int, int, int]] = None,
    roi_scale: float = 0.35,
    fixed_side: Optional[int] = None,
    prefer_hotspot: bool = True,
) -> Tuple[int, int, int, int]:
    """Detect fingertip ROI and fall back to prior ROI when uncertain."""
    roi, _ = detect_fingertip_roi_with_status(
        frame=frame,
        prev_roi=prev_roi,
        roi_scale=roi_scale,
        fixed_side=fixed_side,
        prefer_hotspot=prefer_hotspot,
    )
    return roi


def detect_fingertip_roi_with_status(
    frame: np.ndarray,
    prev_roi: Optional[Tuple[int, int, int, int]] = None,
    roi_scale: float = 0.35,
    fixed_side: Optional[int] = None,
    prefer_hotspot: bool = True,
) -> Tuple[Tuple[int, int, int, int], bool]:
    """Detect fingertip ROI and return (roi, found_flag)."""
    frame_h, frame_w = frame.shape[:2]
    fallback = prev_roi if prev_roi is not None else central_square_roi(frame.shape, roi_scale=roi_scale)

    # Prefer transmission hotspot during light-on stages for better tracking.
    if prefer_hotspot:
        hotspot_roi = _detect_transmission_hotspot_roi(frame, prev_roi=prev_roi, fixed_side=fixed_side)
        if hotspot_roi is not None:
            return hotspot_roi, True

    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # Combined skin masks increase robustness under varying illumination.
    mask_ycrcb = cv2.inRange(ycrcb, (0, 128, 70), (255, 180, 150))
    mask_hsv = cv2.inRange(hsv, (0, 20, 40), (40, 255, 255))
    mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    min_area = 0.0035 * frame_h * frame_w
    local_contours, global_contours = _collect_contours(
        mask=mask,
        prev_roi=prev_roi,
        frame_w=frame_w,
        frame_h=frame_h,
        local_scale=3.4,
    )
    cnt = _select_best_contour(local_contours, prev_roi=prev_roi, min_area=min_area)
    if cnt is None:
        cnt = _select_best_contour(global_contours, prev_roi=prev_roi, min_area=min_area)
    if cnt is None:
        return fallback, False

    moments = cv2.moments(cnt)
    if abs(moments["m00"]) < EPS:
        return fallback, False
    cx = float(moments["m10"] / moments["m00"])
    cy = float(moments["m01"] / moments["m00"])

    points = cnt[:, 0, :].astype(np.float32)
    center = np.array([cx, cy], dtype=np.float32)
    dists = np.linalg.norm(points - center, axis=1)
    tip = points[int(np.argmax(dists))]

    # Move center slightly inward to capture perfused tissue, not edge/background.
    roi_center = 0.72 * tip + 0.28 * center

    if fixed_side is None:
        _, _, bw, bh = cv2.boundingRect(cnt)
        auto_side = int(0.6 * min(bw, bh))
        side = int(np.clip(auto_side, 40, int(0.45 * min(frame_h, frame_w))))
    else:
        side = int(fixed_side)

    candidate = _clamp_square_roi(float(roi_center[0]), float(roi_center[1]), side, frame_w, frame_h)
    if prev_roi is not None:
        pcx, pcy = _roi_center(prev_roi)
        ccx, ccy = _roi_center(candidate)
        jump = float(np.hypot(ccx - pcx, ccy - pcy))
        jump_limit = max(prev_roi[2], prev_roi[3]) * 2.3
        if jump > jump_limit:
            return fallback, False
    return candidate, True


def capture_ambient_baseline(
    camera: CameraController,
    duration_sec: float = 2.0,
    roi_scale: float = 0.42,
    window_name: str = "Hemoglobin Prototype",
) -> AmbientResult:
    """Capture ambient baseline with illumination off.

    Biomedical rationale: removing ambient RGB bias isolates transmission changes
    driven by tissue optical absorption.
    """

    first_frame = camera.read()
    roi = central_square_roi(first_frame.shape, roi_scale=roi_scale)

    collected_time = 0.0
    prev_tick = time.perf_counter()
    sum_bgr = np.zeros(3, dtype=np.float64)
    frame_count = 0

    while collected_time < duration_sec:
        frame = camera.read()
        now = time.perf_counter()
        dt = now - prev_tick
        prev_tick = now

        x, y, w, h = roi

        roi_frame = frame[y : y + h, x : x + w]
        sum_bgr += roi_frame.reshape(-1, 3).mean(axis=0)
        frame_count += 1
        collected_time += dt

        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 255, 0), 2)
        cv2.putText(
            overlay,
            f"Ambient capture: {collected_time:0.1f}/{duration_sec:.1f}s",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.imshow(window_name, overlay)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    if frame_count == 0:
        raise RuntimeError("Ambient capture failed: no frames collected.")

    baseline_bgr = (sum_bgr / frame_count).astype(np.float32)
    return AmbientResult(baseline_bgr=baseline_bgr, roi=roi, frame_count=frame_count)


def capture_white_reference(
    camera: CameraController,
    ambient_bgr: np.ndarray,
    roi: Tuple[int, int, int, int],
    duration_sec: float = 2.0,
    window_name: str = "Hemoglobin Prototype",
) -> WhiteReferenceResult:
    """Capture incident-light reference on white target under active illumination.

    Biomedical rationale:
    I0 is measured from bright uniform material so later tissue transmission can be
    normalized before absorbance-domain analysis.
    """
    x, y, w, h = roi
    collected_time = 0.0
    prev_tick = time.perf_counter()
    sum_i0 = np.zeros(3, dtype=np.float64)
    frame_count = 0

    while collected_time < duration_sec:
        frame = camera.read()
        now = time.perf_counter()
        dt = now - prev_tick
        prev_tick = now

        roi_frame = frame[y : y + h, x : x + w].astype(np.float32)
        corrected = np.clip(roi_frame - ambient_bgr.reshape(1, 1, 3), 0.0, 255.0)
        mean_bgr = corrected.reshape(-1, 3).mean(axis=0)

        # Ignore dark frames if the light source is accidentally off.
        valid = float(mean_bgr.mean()) > 5.0
        if valid:
            sum_i0 += mean_bgr
            frame_count += 1
            collected_time += dt

        overlay = frame.copy()
        box_color = (255, 255, 255) if valid else (0, 80, 255)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), box_color, 2)
        cv2.putText(
            overlay,
            f"White calibration: {collected_time:0.1f}/{duration_sec:.1f}s",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        if not valid:
            cv2.putText(
                overlay,
                "Low signal: keep light ON and white paper in ROI",
                (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 80, 255),
                2,
            )
        cv2.imshow(window_name, overlay)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    if frame_count == 0:
        raise RuntimeError("White calibration failed: no valid bright frames collected.")

    i0_bgr = (sum_i0 / frame_count).astype(np.float32)
    return WhiteReferenceResult(i0_bgr=i0_bgr, roi=roi, frame_count=frame_count)
