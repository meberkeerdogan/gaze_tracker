"""
calibration.py – Interactive 9-point calibration procedure.

Renders a sequence of dots on the cockpit window.
The user fixates each dot; iris data is collected and a polynomial mapping
from raw iris position -> normalised screen gaze position is fitted.

Usage (called from main.py):
    calibrator = Calibrator(cockpit_display, eye_tracker, gaze_estimator)
    success = calibrator.run(camera_cap, window_name)
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import (
    DISPLAY_WIDTH, DISPLAY_HEIGHT,
    CALIB_POINTS, CALIB_DWELL_SEC, CALIB_SETTLE_SEC,
    CALIB_DOT_RADIUS, CALIB_FILE,
    WHITE, BLACK, ACCENT_CLR, SUCCESS_CLR, WARN_CLR,
)
from src.eye_tracker import EyeTracker, EyeTrackingResult
from src.gaze_estimator import GazeEstimator


class Calibrator:
    """Runs the interactive calibration sequence and fits a gaze model."""

    def __init__(self,
                 eye_tracker:     EyeTracker,
                 gaze_estimator:  GazeEstimator,
                 cockpit_bg:      np.ndarray) -> None:
        self._tracker   = eye_tracker
        self._estimator = gaze_estimator
        self._bg        = cockpit_bg.copy()

    # ------------------------------------------------------------------
    def run(self, cap: cv2.VideoCapture, window_name: str) -> bool:
        """
        Blocking calibration loop.  Returns True on success, False if aborted.
        """
        collected_iris:   List[Tuple[float, float]] = []   # raw iris (x,y)
        collected_screen: List[Tuple[float, float]] = []   # target (x,y) norm

        points = list(CALIB_POINTS)

        for idx, (tx_norm, ty_norm) in enumerate(points):
            tx_px = int(tx_norm * DISPLAY_WIDTH)
            ty_px = int(ty_norm * DISPLAY_HEIGHT)

            t_appear = time.time()
            phase    = "settle"   # settle -> collect -> done
            frame_iris: List[Tuple[float, float]] = []

            while True:
                ret, cam_frame = cap.read()
                if not ret:
                    continue

                # Must match the flip applied in main.py so features are consistent
                cam_frame = cv2.flip(cam_frame, 1)
                eye_data = self._tracker.process(cam_frame)
                now      = time.time()
                elapsed  = now - t_appear

                # State machine
                if phase == "settle" and elapsed >= CALIB_SETTLE_SEC:
                    phase = "collect"
                elif phase == "collect":
                    if elapsed >= CALIB_SETTLE_SEC + CALIB_DWELL_SEC:
                        phase = "done"
                    elif not eye_data.is_blinking and eye_data.face_detected:
                        ix, iy = self._mean_iris(eye_data)
                        if ix is not None:
                            frame_iris.append((ix, iy))

                # Render calibration screen
                display = self._render(idx, len(points), tx_px, ty_px,
                                       phase, elapsed)
                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:   # ESC or q -> abort
                    return False

                if phase == "done":
                    break

            if frame_iris:
                arr = np.array(frame_iris, dtype=np.float64)
                # Outlier rejection: discard samples more than 1.5 std devs from mean
                for axis in range(2):
                    col  = arr[:, axis]
                    mask = np.abs(col - col.mean()) <= 1.5 * (col.std() + 1e-9)
                    arr  = arr[mask]
                if len(arr) >= 3:
                    med_ix = float(np.median(arr[:, 0]))
                    med_iy = float(np.median(arr[:, 1]))
                    collected_iris.append((med_ix, med_iy))
                    collected_screen.append((tx_norm, ty_norm))

        # Need at least 4 points to fit the model
        if len(collected_iris) < 4:
            self._show_message(window_name,
                               "Calibration failed: not enough data.",
                               color=WARN_CLR)
            time.sleep(2)
            return False

        coef_x, coef_y = self._fit(collected_iris, collected_screen)
        self._estimator.set_calibration(coef_x, coef_y)
        self._save(coef_x, coef_y)

        self._show_message(window_name,
                           f"Calibration complete! ({len(collected_iris)} points)",
                           color=SUCCESS_CLR)
        time.sleep(1.5)
        return True

    # ── Private helpers ─────────────────────────────────────────────────

    def _render(self, idx: int, total: int,
                tx_px: int, ty_px: int,
                phase: str, elapsed: float) -> np.ndarray:
        frame = self._bg.copy()

        # Dark overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                      (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # Instructions
        cv2.putText(frame, "CALIBRATION – Look at each dot and hold still",
                    (DISPLAY_WIDTH // 2 - 320, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, f"Point {idx + 1} / {total}   [ESC to abort]",
                    (DISPLAY_WIDTH // 2 - 130, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1,
                    cv2.LINE_AA)

        # Progress dots (small squares at the top)
        for i, (px_n, py_n) in enumerate(CALIB_POINTS[:total]):
            col = SUCCESS_CLR if i < idx else ((200, 200, 200) if i > idx
                                               else ACCENT_CLR)
            cx_ = int(px_n * DISPLAY_WIDTH)
            cy_ = 90 + i * 0      # show as horizontal progress bar
            _ = cx_  # suppress warning

        # Main calibration dot
        radius = CALIB_DOT_RADIUS
        if phase == "settle":
            # Pulsing ring while settling
            progress = min(1.0, elapsed / CALIB_SETTLE_SEC)
            outer_r  = int(radius + 14 * (1 - progress))
            cv2.circle(frame, (tx_px, ty_px), outer_r, ACCENT_CLR, 2,
                       cv2.LINE_AA)
            cv2.circle(frame, (tx_px, ty_px), radius, WHITE, -1, cv2.LINE_AA)
        elif phase == "collect":
            # Fill arc showing collection progress
            progress = min(1.0, (elapsed - CALIB_SETTLE_SEC) / CALIB_DWELL_SEC)
            cv2.circle(frame, (tx_px, ty_px), radius + 4,
                       ACCENT_CLR, 3, cv2.LINE_AA)
            cv2.circle(frame, (tx_px, ty_px), radius, WHITE, -1, cv2.LINE_AA)
            # Progress arc
            angle = int(360 * progress)
            axes  = (radius + 4, radius + 4)
            cv2.ellipse(frame, (tx_px, ty_px), axes, -90, 0, angle,
                        SUCCESS_CLR, 3, cv2.LINE_AA)
        else:
            cv2.circle(frame, (tx_px, ty_px), radius, SUCCESS_CLR, -1,
                       cv2.LINE_AA)

        # Crosshair
        cv2.line(frame, (tx_px - radius - 8, ty_px),
                 (tx_px + radius + 8, ty_px), WHITE, 1, cv2.LINE_AA)
        cv2.line(frame, (tx_px, ty_px - radius - 8),
                 (tx_px, ty_px + radius + 8), WHITE, 1, cv2.LINE_AA)

        return frame

    def _show_message(self, window_name: str, msg: str,
                      color=(255, 255, 255)) -> None:
        frame = self._bg.copy()
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                      BLACK, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        size, _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        x = (DISPLAY_WIDTH  - size[0]) // 2
        y = (DISPLAY_HEIGHT + size[1]) // 2
        cv2.putText(frame, msg, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
        cv2.imshow(window_name, frame)
        cv2.waitKey(1)

    @staticmethod
    def _mean_iris(eye_data: EyeTrackingResult
                   ) -> Tuple[Optional[float], Optional[float]]:
        """
        Returns the same head-movement-invariant features used by GazeEstimator:
          x = mean(-offset_x)       – lateral iris position relative to eye width
          y = mean(iris_y_in_eye)   – iris vertical position within eye opening
        Calibration data must use identical features to the inference pipeline.
        """
        xs, ys = [], []
        for iris in (eye_data.right_iris, eye_data.left_iris):
            if iris is not None:
                xs.append(float(iris.offset_x))   # pre-flipped frame: +offset_x = gaze right
                ys.append(float(iris.iris_y_in_eye))
        if not xs:
            return None, None
        return float(np.mean(xs)), float(np.mean(ys))

    @staticmethod
    def _fit(iris_pts: List[Tuple[float, float]],
             screen_pts: List[Tuple[float, float]]
             ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit a polynomial mapping: [1, ix, iy, ix*iy, ix², iy²] -> screen (x, y).
        Uses numpy least-squares.
        """
        n = len(iris_pts)
        X = np.zeros((n, 6), dtype=np.float64)
        for i, (ix, iy) in enumerate(iris_pts):
            X[i] = [1.0, ix, iy, ix * iy, ix ** 2, iy ** 2]

        ys_x = np.array([p[0] for p in screen_pts], dtype=np.float64)
        ys_y = np.array([p[1] for p in screen_pts], dtype=np.float64)

        coef_x, _, _, _ = np.linalg.lstsq(X, ys_x, rcond=None)
        coef_y, _, _, _ = np.linalg.lstsq(X, ys_y, rcond=None)
        return coef_x, coef_y

    @staticmethod
    def _save(coef_x: np.ndarray, coef_y: np.ndarray) -> None:
        import os
        os.makedirs(os.path.dirname(CALIB_FILE) or ".", exist_ok=True)
        np.savez(CALIB_FILE, coef_x=coef_x, coef_y=coef_y)
