"""
gaze_estimator.py – Maps raw eye-tracking data to a normalised (x, y) screen
gaze point and classifies it into OUTSIDE / INSIDE / UNKNOWN zones.

Two modes:
  • Uncalibrated  – head-pose yaw/pitch + iris fine-correction (works out of
                    the box but is less accurate).
  • Calibrated    – polynomial fit built by Calibrator; loaded automatically
                    if logs/calibration.npz exists.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.config import (
    HEAD_POSE_3D,
    MAX_HEAD_YAW_DEG, MAX_HEAD_PITCH_DEG,
    IRIS_WEIGHT, GAZE_SMOOTH_ALPHA,
    ZONE_OUTSIDE, ZONE_INSIDE, ZONE_UNKNOWN,
    OUTSIDE_Y_MAX, INSIDE_Y_MIN,
    CALIB_FILE,
)
from src.eye_tracker import EyeTrackingResult


# ─── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class GazePoint:
    """Output of GazeEstimator.estimate()."""
    x:          float   # Normalised 0-1 horizontal (0=left)
    y:          float   # Normalised 0-1 vertical   (0=top)
    zone:       str     # ZONE_OUTSIDE | ZONE_INSIDE | ZONE_UNKNOWN
    confidence: float   # 0-1, based on tracking quality
    is_blink:   bool
    yaw_deg:    float   = 0.0
    pitch_deg:  float   = 0.0


# ─── GazeEstimator ────────────────────────────────────────────────────────────

class GazeEstimator:
    """Converts EyeTrackingResult -> GazePoint."""

    def __init__(self) -> None:
        self._smooth_x: float = 0.5
        self._smooth_y: float = 0.5
        self._last_gaze: Optional[GazePoint] = None

        # Calibration coefficients (set by load_calibration or Calibrator)
        self._calib_coef_x: Optional[np.ndarray] = None
        self._calib_coef_y: Optional[np.ndarray] = None
        self.is_calibrated: bool = False

        # Try loading saved calibration automatically
        if os.path.isfile(CALIB_FILE):
            try:
                self.load_calibration(CALIB_FILE)
            except Exception:
                pass

    # ------------------------------------------------------------------
    def estimate(self, result: EyeTrackingResult) -> GazePoint:
        """
        Return a GazePoint for this frame.
        If face is not detected, returns ZONE_UNKNOWN with last known position.
        """
        if not result.face_detected:
            return GazePoint(
                x=self._smooth_x, y=self._smooth_y,
                zone=ZONE_UNKNOWN, confidence=0.0, is_blink=False)

        if result.is_blinking:
            gp = self._last_gaze or GazePoint(
                x=self._smooth_x, y=self._smooth_y,
                zone=ZONE_UNKNOWN, confidence=0.3, is_blink=True)
            gp.is_blink = True
            return gp

        yaw, pitch = self._head_pose(result)
        raw_x, raw_y = self._raw_iris_position(result)

        if self.is_calibrated and raw_x is not None:
            gaze_x, gaze_y = self._apply_calibration(raw_x, raw_y)
        else:
            gaze_x, gaze_y = self._heuristic(yaw, pitch,
                                              result.right_iris,
                                              result.left_iris)

        # Clamp
        gaze_x = float(np.clip(gaze_x, 0.0, 1.0))
        gaze_y = float(np.clip(gaze_y, 0.0, 1.0))

        # Exponential moving average smoothing
        self._smooth_x = GAZE_SMOOTH_ALPHA * self._smooth_x + (1 - GAZE_SMOOTH_ALPHA) * gaze_x
        self._smooth_y = GAZE_SMOOTH_ALPHA * self._smooth_y + (1 - GAZE_SMOOTH_ALPHA) * gaze_y

        confidence = self._confidence(result)
        zone = self._classify(self._smooth_x, self._smooth_y, confidence)

        gp = GazePoint(
            x=self._smooth_x, y=self._smooth_y,
            zone=zone, confidence=confidence, is_blink=False,
            yaw_deg=yaw, pitch_deg=pitch,
        )
        self._last_gaze = gp
        return gp

    # ------------------------------------------------------------------
    def set_calibration(self, coef_x: np.ndarray, coef_y: np.ndarray) -> None:
        """Accept polynomial coefficients from Calibrator."""
        self._calib_coef_x = coef_x
        self._calib_coef_y = coef_y
        self.is_calibrated = True

    def load_calibration(self, path: str) -> None:
        data = np.load(path)
        self._calib_coef_x = data["coef_x"]
        self._calib_coef_y = data["coef_y"]
        self.is_calibrated = True

    def reset_calibration(self) -> None:
        self._calib_coef_x = None
        self._calib_coef_y = None
        self.is_calibrated = False

    # ── Private helpers ─────────────────────────────────────────────────

    @staticmethod
    def _head_pose(result: EyeTrackingResult) -> Tuple[float, float]:
        """Return (yaw_deg, pitch_deg) using solvePnP."""
        if result.head_pose_pts_2d is None or result.frame_shape is None:
            return 0.0, 0.0

        h, w = result.frame_shape
        f   = float(w)
        cam = np.array([[f, 0, w / 2],
                        [0, f, h / 2],
                        [0, 0, 1.0 ]], dtype=np.float64)
        dist = np.zeros((4, 1), dtype=np.float64)

        ok, rvec, _tvec = cv2.solvePnP(
            HEAD_POSE_3D, result.head_pose_pts_2d,
            cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return 0.0, 0.0

        rmat, _ = cv2.Rodrigues(rvec)
        sy = math.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)

        if sy > 1e-6:
            pitch = math.atan2(-rmat[2, 0], sy)
            yaw   = math.atan2( rmat[1, 0], rmat[0, 0])
        else:
            pitch = math.atan2(-rmat[2, 0], sy)
            yaw   = 0.0

        return math.degrees(yaw), math.degrees(pitch)

    @staticmethod
    def _raw_iris_position(result: EyeTrackingResult
                            ) -> Tuple[Optional[float], Optional[float]]:
        """Return mean normalised iris (x, y) in the camera image."""
        xs, ys = [], []
        for iris in (result.right_iris, result.left_iris):
            if iris is not None:
                xs.append(float(iris.center_norm[0]))
                ys.append(float(iris.center_norm[1]))
        if not xs:
            return None, None
        return float(np.mean(xs)), float(np.mean(ys))

    def _apply_calibration(self, iris_x: float, iris_y: float
                            ) -> Tuple[float, float]:
        """Map raw iris normalised coords through the fitted polynomial."""
        feat = np.array([1.0, iris_x, iris_y,
                         iris_x * iris_y,
                         iris_x ** 2, iris_y ** 2])
        gx = float(np.dot(self._calib_coef_x, feat))
        gy = float(np.dot(self._calib_coef_y, feat))
        return gx, gy

    @staticmethod
    def _heuristic(yaw: float, pitch: float,
                   right_iris, left_iris) -> Tuple[float, float]:
        """
        Fallback without calibration:
          - Head yaw  -> primary left/right estimate
          - Head pitch -> primary up/down estimate
          - Iris offset adds fine correction
        """
        # Camera is facing the person; looking right = negative yaw in OpenCV convention
        # yaw > 0 -> head turned to viewer's left = person's right -> gaze right on screen
        gaze_x = 0.5 + (yaw   / MAX_HEAD_YAW_DEG)   * 0.5
        gaze_y = 0.5 - (pitch / MAX_HEAD_PITCH_DEG)  * 0.5

        # Average iris fine-correction from both eyes
        offsets_x, offsets_y = [], []
        for iris in (right_iris, left_iris):
            if iris is not None:
                # Mirror x: iris moves left in image when looking right
                offsets_x.append(-iris.offset_x)
                offsets_y.append( iris.offset_y)

        if offsets_x:
            gaze_x += float(np.mean(offsets_x)) * IRIS_WEIGHT
            gaze_y += float(np.mean(offsets_y)) * IRIS_WEIGHT

        return gaze_x, gaze_y

    @staticmethod
    def _confidence(result: EyeTrackingResult) -> float:
        """Rough confidence score 0-1."""
        if not result.face_detected:
            return 0.0
        ear = (result.right_ear + result.left_ear) / 2
        # Low EAR = about to blink -> lower confidence
        ear_score = min(1.0, ear / 0.3)
        iris_ok = (result.right_iris is not None) and (result.left_iris is not None)
        return float(ear_score * (1.0 if iris_ok else 0.6))

    @staticmethod
    def _classify(x: float, y: float, confidence: float) -> str:
        if confidence < 0.15:
            return ZONE_UNKNOWN
        if y <= OUTSIDE_Y_MAX:
            return ZONE_OUTSIDE
        if y >= INSIDE_Y_MIN:
            return ZONE_INSIDE
        # Glareshield dead-band -> inherit last zone (return UNKNOWN for now)
        return ZONE_UNKNOWN
