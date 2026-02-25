"""
eye_tracker.py – Wraps MediaPipe Face Landmarker (Tasks API, mediapipe >= 0.10)
to extract iris positions, eye aspect ratio (blink detection), and head-pose
landmarks.

On first run the face_landmarker.task model (~3.5 MB) is downloaded
automatically to assets/face_landmarker.task.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from typing import Optional, List, Tuple

import cv2
import mediapipe as mp
import numpy as np

# ── Tasks API ────────────────────────────────────────────────────────────────
from mediapipe.tasks import python as tasks_python
from mediapipe.tasks.python import vision as tasks_vision

from src.config import (
    RIGHT_IRIS, LEFT_IRIS,
    RIGHT_EYE_OUTER, RIGHT_EYE_INNER,
    LEFT_EYE_INNER,  LEFT_EYE_OUTER,
    RIGHT_EAR_PTS, LEFT_EAR_PTS,
    RIGHT_EYE_TOP_LID, RIGHT_EYE_BOT_LID,
    LEFT_EYE_TOP_LID,  LEFT_EYE_BOT_LID,
    HEAD_POSE_IDS,
    BLINK_EAR_THRESHOLD,
    MEDIAPIPE_MIN_CONF,
)

# ── Model download ────────────────────────────────────────────────────────────
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
_MODEL_PATH = os.path.join("assets", "face_landmarker.task")


def _ensure_model() -> str:
    """Download face-landmarker model on first run. Returns local path."""
    os.makedirs(os.path.dirname(_MODEL_PATH), exist_ok=True)
    if not os.path.isfile(_MODEL_PATH):
        print("  Downloading face landmarker model (~3.5 MB) – first run only...",
              flush=True)
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print(f"  Model saved: {_MODEL_PATH}")
    return _MODEL_PATH


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class IrisInfo:
    """Iris position data for one eye."""
    center_norm:   np.ndarray   # Normalised (x, y) in camera image [0-1]
    center_px:     np.ndarray   # Pixel (x, y)
    outer_px:      np.ndarray   # Outer corner pixel (lateral)
    inner_px:      np.ndarray   # Inner corner pixel (medial, near nose)
    eye_width:     float        # Pixel distance between corners
    offset_x:      float        # Iris x offset from eye centre / eye_width
    offset_y:      float        # Iris y offset from eye centre / eye_width
    iris_y_in_eye: float        # Iris vertical position within eye opening (0=top, 0.5=centre, 1=bottom)


@dataclass
class EyeTrackingResult:
    """All tracking data returned for one camera frame."""
    face_detected:      bool                 = False
    right_iris:         Optional[IrisInfo]   = None
    left_iris:          Optional[IrisInfo]   = None
    right_ear:          float                = 0.0
    left_ear:           float                = 0.0
    is_blinking:        bool                 = False
    head_pose_pts_2d:   Optional[np.ndarray] = None   # shape (6, 2)  pixel coords
    all_landmarks_norm: Optional[np.ndarray] = None   # shape (478, 3) normalised
    frame_shape:        Tuple[int, int]      = (480, 640)  # (h, w)


# ── EyeTracker ────────────────────────────────────────────────────────────────

class EyeTracker:
    """Processes BGR camera frames using MediaPipe Face Landmarker (Tasks API)."""

    def __init__(self) -> None:
        model_path = _ensure_model()

        options = tasks_vision.FaceLandmarkerOptions(
            base_options=tasks_python.BaseOptions(
                model_asset_path=model_path),
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=MEDIAPIPE_MIN_CONF,
            min_face_presence_confidence=MEDIAPIPE_MIN_CONF,
            min_tracking_confidence=MEDIAPIPE_MIN_CONF,
        )
        self._landmarker = tasks_vision.FaceLandmarker.create_from_options(options)

    # ------------------------------------------------------------------
    def process(self, frame: np.ndarray) -> EyeTrackingResult:
        """Process a BGR frame. Returns EyeTrackingResult. Frame is not modified."""
        h, w = frame.shape[:2]
        result = EyeTrackingResult(frame_shape=(h, w))

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        detected = self._landmarker.detect(mp_image)

        if not detected.face_landmarks:
            return result

        # Convert landmark list -> numpy array (478, 3) normalised coords
        raw = detected.face_landmarks[0]
        lm  = np.array([[p.x, p.y, p.z] for p in raw], dtype=np.float32)

        result.face_detected      = True
        result.all_landmarks_norm = lm

        # Iris data
        result.right_iris = self._iris_info(
            lm, RIGHT_IRIS, RIGHT_EYE_OUTER, RIGHT_EYE_INNER,
            RIGHT_EYE_TOP_LID, RIGHT_EYE_BOT_LID, w, h)
        result.left_iris  = self._iris_info(
            lm, LEFT_IRIS,  LEFT_EYE_OUTER,  LEFT_EYE_INNER,
            LEFT_EYE_TOP_LID,  LEFT_EYE_BOT_LID,  w, h)

        # Eye Aspect Ratio (blink detection)
        result.right_ear   = self._ear(lm, RIGHT_EAR_PTS, w, h)
        result.left_ear    = self._ear(lm, LEFT_EAR_PTS,  w, h)
        result.is_blinking = (result.right_ear < BLINK_EAR_THRESHOLD and
                               result.left_ear  < BLINK_EAR_THRESHOLD)

        # Head-pose landmarks (2D pixel coords for solvePnP)
        pts_2d = np.array(
            [[int(lm[i][0] * w), int(lm[i][1] * h)] for i in HEAD_POSE_IDS],
            dtype=np.float64)
        result.head_pose_pts_2d = pts_2d

        return result

    # ------------------------------------------------------------------
    def draw_debug_overlay(self, frame: np.ndarray,
                           result: EyeTrackingResult) -> np.ndarray:
        """Return a copy of frame annotated with face contour, iris rings, EAR."""
        out = frame.copy()
        h, w = frame.shape[:2]

        if not result.face_detected or result.all_landmarks_norm is None:
            cv2.putText(out, "NO FACE DETECTED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 60, 220), 2,
                        cv2.LINE_AA)
            return out

        lm = result.all_landmarks_norm

        # Sparse face contour
        CONTOUR = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361,
                   288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
                   150, 136, 172, 58,  132, 93,  234, 127, 162, 21,  54,
                   103, 67, 109]
        pts = [(int(lm[i][0] * w), int(lm[i][1] * h)) for i in CONTOUR]
        for i in range(len(pts)):
            cv2.line(out, pts[i], pts[(i + 1) % len(pts)],
                     (55, 55, 75), 1, cv2.LINE_AA)

        # Eye outlines
        for eye_ids in (RIGHT_EAR_PTS, LEFT_EAR_PTS):
            epts = [(int(lm[i][0] * w), int(lm[i][1] * h)) for i in eye_ids]
            for i in range(len(epts)):
                cv2.line(out, epts[i], epts[(i + 1) % len(epts)],
                         (120, 120, 160), 1, cv2.LINE_AA)

        # Iris circles + centre dot
        for iris_info, color in [(result.right_iris, (0, 255,  80)),
                                  (result.left_iris,  (0, 180, 255))]:
            if iris_info is None:
                continue
            cx, cy = int(iris_info.center_px[0]), int(iris_info.center_px[1])
            r = max(2, int(iris_info.eye_width * 0.22))
            cv2.circle(out, (cx, cy), r, color, 2, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), 2, (0, 0, 255), -1)

        # EAR / blink status
        ear_avg = (result.right_ear + result.left_ear) / 2
        label   = f"EAR:{ear_avg:.2f}{'  BLINK' if result.is_blinking else ''}"
        cv2.putText(out, label, (8, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 100), 1,
                    cv2.LINE_AA)
        return out

    # ------------------------------------------------------------------
    def release(self) -> None:
        self._landmarker.close()

    # ── Internal helpers ────────────────────────────────────────────────

    @staticmethod
    def _iris_info(lm: np.ndarray, iris_ids: List[int],
                   outer_id: int, inner_id: int,
                   top_lid_ids: List[int], bot_lid_ids: List[int],
                   w: int, h: int) -> IrisInfo:
        iris_pts_norm = lm[iris_ids]
        centre_norm   = iris_pts_norm[:, :2].mean(axis=0)
        centre_px     = centre_norm * np.array([w, h])

        outer_px = lm[outer_id][:2] * np.array([w, h])
        inner_px = lm[inner_id][:2] * np.array([w, h])

        eye_centre = (outer_px + inner_px) / 2
        eye_width  = float(np.linalg.norm(outer_px - inner_px)) + 1e-6

        offset_x = float((centre_px[0] - eye_centre[0]) / eye_width)
        offset_y = float((centre_px[1] - eye_centre[1]) / (eye_width * 0.6 + 1e-6))

        # Iris vertical position within the eye opening (0=top lid, 1=bottom lid).
        # Clamp minimum eye_h to avoid division blowing up when the eye is barely open
        # or when noisy landmark detection makes top/bottom lids almost overlap.
        top_y = float(np.mean([lm[i][1] for i in top_lid_ids]))
        bot_y = float(np.mean([lm[i][1] for i in bot_lid_ids]))
        eye_h = max(bot_y - top_y, 0.012) + 1e-6   # 0.012 ≈ min reliable opening
        iris_y_in_eye = float(np.clip((centre_norm[1] - top_y) / eye_h, 0.0, 1.0))

        return IrisInfo(
            center_norm=centre_norm,
            center_px=centre_px,
            outer_px=outer_px,
            inner_px=inner_px,
            eye_width=eye_width,
            offset_x=offset_x,
            offset_y=offset_y,
            iris_y_in_eye=iris_y_in_eye,
        )

    @staticmethod
    def _ear(lm: np.ndarray, ids: List[int], w: int, h: int) -> float:
        """Eye Aspect Ratio = (||P2-P6|| + ||P3-P5||) / (2 * ||P1-P4||)"""
        pts = lm[ids][:, :2] * np.array([w, h])
        a   = np.linalg.norm(pts[1] - pts[5])
        b   = np.linalg.norm(pts[2] - pts[4])
        c   = np.linalg.norm(pts[0] - pts[3]) + 1e-6
        return float((a + b) / (2.0 * c))
