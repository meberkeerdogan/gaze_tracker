"""
session_manager.py – Records per-frame gaze events to memory, computes
running statistics, and serialises the session to a JSON log file.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any

from src.config import LOGS_DIR, ZONE_OUTSIDE, ZONE_INSIDE, ZONE_UNKNOWN
from src.gaze_estimator import GazePoint


# ─── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class GazeEvent:
    timestamp:  float   # Seconds from session start
    zone:       str
    gaze_x:     float
    gaze_y:     float
    confidence: float
    is_blink:   bool


@dataclass
class SessionStats:
    """Live / final statistics."""
    elapsed_sec:   float = 0.0
    fps:           float = 0.0
    calibrated:    bool  = False

    outside_sec:   float = 0.0
    inside_sec:    float = 0.0
    unknown_sec:   float = 0.0

    outside_pct:   float = 0.0
    inside_pct:    float = 0.0

    transitions:   int   = 0   # Zone changes (excl. UNKNOWN)
    blink_count:   int   = 0

    # Longest fixation
    max_outside_fixation_sec: float = 0.0
    max_inside_fixation_sec:  float = 0.0

    # Current fixation streak
    current_zone:     str   = ZONE_UNKNOWN
    current_streak:   float = 0.0


# ─── SessionManager ───────────────────────────────────────────────────────────

class SessionManager:
    """
    Call update() once per frame.
    Access stats via get_stats().
    Call save() at session end.
    """

    def __init__(self, mode: str = "test", session_name: str = "") -> None:
        self._mode         = mode
        self._session_name = session_name or _timestamp_str()
        self._start_time   = time.time()
        self._events:  List[GazeEvent] = []

        # Running state
        self._prev_zone:       str   = ZONE_UNKNOWN
        self._zone_start_time: float = time.time()
        self._zone_durations:  Dict[str, float] = {
            ZONE_OUTSIDE: 0.0,
            ZONE_INSIDE:  0.0,
            ZONE_UNKNOWN: 0.0,
        }
        self._transitions:   int   = 0
        self._blink_count:   int   = 0
        self._frame_count:   int   = 0
        self._fps_window:    List[float] = []
        self._fps:           float = 0.0

        self._max_fixation:  Dict[str, float] = {
            ZONE_OUTSIDE: 0.0,
            ZONE_INSIDE:  0.0,
        }

    # ------------------------------------------------------------------
    def update(self, gaze: Optional[GazePoint]) -> None:
        """Call once per captured frame."""
        now     = time.time()
        elapsed = now - self._start_time

        self._frame_count += 1
        self._fps_window.append(now)
        # Keep only last 60 timestamps for FPS calculation
        self._fps_window = [t for t in self._fps_window if now - t <= 2.0]
        if len(self._fps_window) > 1:
            self._fps = len(self._fps_window) / (
                self._fps_window[-1] - self._fps_window[0] + 1e-6)

        if gaze is None:
            self._close_zone_streak(now, ZONE_UNKNOWN)
            return

        if gaze.is_blink:
            self._blink_count += 1
            return

        # Record event
        self._events.append(GazeEvent(
            timestamp  = round(elapsed, 3),
            zone       = gaze.zone,
            gaze_x     = round(gaze.x, 4),
            gaze_y     = round(gaze.y, 4),
            confidence = round(gaze.confidence, 3),
            is_blink   = gaze.is_blink,
        ))

        # Zone tracking
        if gaze.zone != self._prev_zone:
            self._close_zone_streak(now, gaze.zone)

        self._prev_zone = gaze.zone

    def _close_zone_streak(self, now: float, new_zone: str) -> None:
        streak  = now - self._zone_start_time
        prev    = self._prev_zone

        if prev in self._zone_durations:
            self._zone_durations[prev] += streak
        if prev in self._max_fixation:
            if streak > self._max_fixation[prev]:
                self._max_fixation[prev] = streak

        if prev != new_zone and prev != ZONE_UNKNOWN and new_zone != ZONE_UNKNOWN:
            self._transitions += 1

        self._zone_start_time = now

    # ------------------------------------------------------------------
    def get_stats(self, calibrated: bool = False) -> SessionStats:
        """Return a snapshot of current statistics."""
        now     = time.time()
        elapsed = now - self._start_time

        # Flush in-progress streak to get current durations
        current_streak = now - self._zone_start_time
        out_s  = self._zone_durations[ZONE_OUTSIDE] + (
            current_streak if self._prev_zone == ZONE_OUTSIDE else 0.0)
        in_s   = self._zone_durations[ZONE_INSIDE]  + (
            current_streak if self._prev_zone == ZONE_INSIDE  else 0.0)
        unk_s  = self._zone_durations[ZONE_UNKNOWN] + (
            current_streak if self._prev_zone == ZONE_UNKNOWN else 0.0)

        tracked = out_s + in_s
        pct_out = (out_s / tracked * 100) if tracked > 0 else 0.0
        pct_in  = (in_s  / tracked * 100) if tracked > 0 else 0.0

        max_out = max(self._max_fixation[ZONE_OUTSIDE],
                      current_streak if self._prev_zone == ZONE_OUTSIDE else 0.0)
        max_in  = max(self._max_fixation[ZONE_INSIDE],
                      current_streak if self._prev_zone == ZONE_INSIDE  else 0.0)

        return SessionStats(
            elapsed_sec              = elapsed,
            fps                      = self._fps,
            calibrated               = calibrated,
            outside_sec              = out_s,
            inside_sec               = in_s,
            unknown_sec              = unk_s,
            outside_pct              = pct_out,
            inside_pct               = pct_in,
            transitions              = self._transitions,
            blink_count              = self._blink_count,
            max_outside_fixation_sec = max_out,
            max_inside_fixation_sec  = max_in,
            current_zone             = self._prev_zone,
            current_streak           = current_streak,
        )

    # ------------------------------------------------------------------
    def save(self) -> str:
        """Serialise session to JSON.  Returns the file path."""
        os.makedirs(LOGS_DIR, exist_ok=True)
        filename = os.path.join(LOGS_DIR, f"session_{self._session_name}.json")

        stats = self.get_stats()
        payload: Dict[str, Any] = {
            "session_id":   self._session_name,
            "mode":         self._mode,
            "duration_sec": round(stats.elapsed_sec, 2),
            "statistics": {
                "outside_sec":               round(stats.outside_sec, 2),
                "inside_sec":                round(stats.inside_sec, 2),
                "unknown_sec":               round(stats.unknown_sec, 2),
                "outside_pct":               round(stats.outside_pct, 1),
                "inside_pct":                round(stats.inside_pct, 1),
                "transitions":               stats.transitions,
                "blink_count":               stats.blink_count,
                "max_outside_fixation_sec":  round(stats.max_outside_fixation_sec, 2),
                "max_inside_fixation_sec":   round(stats.max_inside_fixation_sec, 2),
            },
            "events": [asdict(e) for e in self._events],
        }

        with open(filename, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        return filename


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _timestamp_str() -> str:
    import datetime
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
