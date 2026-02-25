"""
cockpit_display.py – Renders a procedurally-generated cockpit background and
composes all real-time overlays (gaze dot, zone tints, HUD, camera inset).

The cockpit background is drawn once at startup and cached.
"""

from __future__ import annotations

import math
import time
from typing import Optional, Dict, Any

import cv2
import numpy as np

from src.config import (
    DISPLAY_WIDTH, DISPLAY_HEIGHT,
    PANEL_START_PX, GLARESHIELD_PX, PILLAR_WIDTH_PX,
    SKY_HORIZON, SKY_TOP,
    PANEL_CLR, GLARESHIELD, PILLAR_CLR, BEZEL_CLR, GAUGE_FACE, STRIPE_CLR,
    GAZE_DOT_CLR, GAZE_LOST_CLR, TEXT_CLR, WARN_CLR, ACCENT_CLR,
    SUCCESS_CLR, WHITE, BLACK, AMBER, GREEN_CLR,
    OUTSIDE_TINT, INSIDE_TINT,
    ZONE_OUTSIDE, ZONE_INSIDE, ZONE_UNKNOWN,
)
from src.gaze_estimator import GazePoint


W = DISPLAY_WIDTH
H = DISPLAY_HEIGHT


class CockpitDisplay:
    """
    Main display compositor.

    Call render() each frame to get a BGR image ready for cv2.imshow().
    """

    def __init__(self) -> None:
        self._bg = self._build_cockpit()
        self._start_time = time.time()

    # ------------------------------------------------------------------
    def get_background(self) -> np.ndarray:
        """Return a copy of the pre-rendered cockpit background."""
        return self._bg.copy()

    # ------------------------------------------------------------------
    def render(self, *,
               gaze:        Optional[GazePoint],
               debug:       bool,
               cam_frame:   Optional[np.ndarray],
               session_stats: Optional[Dict[str, Any]],
               paused:      bool = False) -> np.ndarray:
        """
        Compose and return the full display frame.

        Parameters
        ----------
        gaze          : Latest GazePoint (or None if tracking lost)
        debug         : Show gaze dot, zone tint, camera inset
        cam_frame     : BGR camera frame for debug inset (None = skip)
        session_stats : Dict with keys elapsed_sec, zone_counts, fps, etc.
        paused        : If True, draw PAUSED banner
        """
        frame = self._bg.copy()

        if debug:
            frame = self._draw_zone_tint(frame, gaze)
            if gaze is not None and not gaze.is_blink:
                frame = self._draw_gaze_dot(frame, gaze)

        frame = self._draw_hud(frame, gaze, debug, session_stats, paused)

        if debug and cam_frame is not None:
            frame = self._draw_cam_inset(frame, cam_frame)

        return frame

    # ── Overlay helpers ─────────────────────────────────────────────────

    @staticmethod
    def _draw_zone_tint(frame: np.ndarray,
                        gaze: Optional[GazePoint]) -> np.ndarray:
        if gaze is None or gaze.zone == ZONE_UNKNOWN:
            return frame
        overlay = frame.copy()
        color = OUTSIDE_TINT if gaze.zone == ZONE_OUTSIDE else INSIDE_TINT
        if gaze.zone == ZONE_OUTSIDE:
            # Tint sky area
            cv2.rectangle(overlay,
                          (PILLAR_WIDTH_PX, 0),
                          (W - PILLAR_WIDTH_PX, PANEL_START_PX),
                          color, -1)
        else:
            # Tint instrument panel area
            cv2.rectangle(overlay,
                          (0, PANEL_START_PX + GLARESHIELD_PX),
                          (W, H),
                          color, -1)
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
        return frame

    @staticmethod
    def _draw_gaze_dot(frame: np.ndarray, gaze: GazePoint) -> np.ndarray:
        gx = int(gaze.x * W)
        gy = int(gaze.y * H)

        # Outer ring (confidence)
        ring_r = max(6, int(28 * (1.0 - gaze.confidence * 0.5)))
        cv2.circle(frame, (gx, gy), ring_r, GAZE_DOT_CLR, 1, cv2.LINE_AA)
        # Solid centre
        cv2.circle(frame, (gx, gy), 5, GAZE_DOT_CLR, -1, cv2.LINE_AA)
        # Crosshair
        arm = ring_r + 8
        cv2.line(frame, (gx - arm, gy), (gx + arm, gy), GAZE_DOT_CLR, 1,
                 cv2.LINE_AA)
        cv2.line(frame, (gx, gy - arm), (gx, gy + arm), GAZE_DOT_CLR, 1,
                 cv2.LINE_AA)
        return frame

    @staticmethod
    def _draw_hud(frame: np.ndarray,
                  gaze: Optional[GazePoint],
                  debug: bool,
                  stats: Optional[Dict[str, Any]],
                  paused: bool) -> np.ndarray:
        # ── Mode badge (top-left) ────────────────────────────────────────
        mode_text  = "DEBUG" if debug else "TEST"
        mode_color = ACCENT_CLR if debug else (60, 200, 60)
        badge_w    = 90
        cv2.rectangle(frame, (8, 8), (8 + badge_w, 34), BLACK, -1)
        cv2.rectangle(frame, (8, 8), (8 + badge_w, 34), mode_color, 1)
        cv2.putText(frame, mode_text, (16, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, mode_color, 1,
                    cv2.LINE_AA)

        # ── Elapsed timer (top-right) ────────────────────────────────────
        if stats:
            elapsed = stats.get("elapsed_sec", 0.0)
            mins    = int(elapsed) // 60
            secs    = int(elapsed) % 60
            timer   = f"{mins:02d}:{secs:02d}"
            cv2.putText(frame, timer, (W - 95, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_CLR, 1,
                        cv2.LINE_AA)

        # ── Recording dot (test mode) ────────────────────────────────────
        if not debug:
            rec_x = W - 20
            t_blink = int(time.time() * 2) % 2  # blinks once per second
            rec_clr = (0, 0, 220) if t_blink else (0, 0, 120)
            cv2.circle(frame, (rec_x, 16), 7, rec_clr, -1, cv2.LINE_AA)

        # ── Zone badge (debug only) ───────────────────────────────────────
        if debug and gaze:
            zone_label = {ZONE_OUTSIDE: "OUTSIDE COCKPIT",
                          ZONE_INSIDE:  "INSIDE COCKPIT",
                          ZONE_UNKNOWN: "TRACKING LOST"}.get(gaze.zone, "?")
            zone_color = {ZONE_OUTSIDE: OUTSIDE_TINT,
                          ZONE_INSIDE:  (50, 230, 120),
                          ZONE_UNKNOWN: WARN_CLR}.get(gaze.zone, WHITE)

            zw, _ = cv2.getTextSize(zone_label,
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            zx = (W - zw[0]) // 2
            cv2.rectangle(frame, (zx - 8, 8), (zx + zw[0] + 8, 34),
                          BLACK, -1)
            cv2.rectangle(frame, (zx - 8, 8), (zx + zw[0] + 8, 34),
                          zone_color, 1)
            cv2.putText(frame, zone_label, (zx, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, zone_color, 1,
                        cv2.LINE_AA)

            # FPS / confidence
            if stats:
                fps   = stats.get("fps", 0.0)
                conf  = gaze.confidence
                calib = stats.get("calibrated", False)
                info  = (f"FPS:{fps:.0f}  Conf:{conf:.2f}  "
                         f"Yaw:{gaze.yaw_deg:+.1f}°  "
                         f"{'CAL' if calib else 'NO-CAL'}")
                cv2.putText(frame, info, (8, H - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160),
                            1, cv2.LINE_AA)

        # ── PAUSED banner ────────────────────────────────────────────────
        if paused:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (W, H), BLACK, -1)
            cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
            size, _ = cv2.getTextSize("PAUSED", cv2.FONT_HERSHEY_SIMPLEX, 2, 3)
            cv2.putText(frame, "PAUSED",
                        ((W - size[0]) // 2, (H + size[1]) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, WHITE, 3, cv2.LINE_AA)

        return frame

    @staticmethod
    def _draw_cam_inset(frame: np.ndarray,
                        cam_frame: np.ndarray) -> np.ndarray:
        """Paste a small camera feed in the bottom-right corner."""
        INSET_W, INSET_H = 240, 180
        PAD = 10
        x1 = W - INSET_W - PAD
        y1 = H - INSET_H - PAD
        resized = cv2.resize(cam_frame, (INSET_W, INSET_H))
        frame[y1:y1 + INSET_H, x1:x1 + INSET_W] = resized
        cv2.rectangle(frame, (x1, y1), (x1 + INSET_W, y1 + INSET_H),
                      ACCENT_CLR, 1)
        cv2.putText(frame, "CAM", (x1 + 4, y1 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, ACCENT_CLR, 1,
                    cv2.LINE_AA)
        return frame

    # ── Cockpit background builder ───────────────────────────────────────

    @staticmethod
    def _build_cockpit() -> np.ndarray:
        """Procedurally draw a simplified A320-style cockpit interior."""
        img = np.zeros((H, W, 3), dtype=np.uint8)

        panel_y   = PANEL_START_PX
        glare_y   = panel_y
        panel_top = panel_y + GLARESHIELD_PX
        pw        = PILLAR_WIDTH_PX

        # ── Sky gradient ──────────────────────────────────────────────────
        for y in range(panel_y):
            t = y / panel_y
            b = int(SKY_TOP[0] + (SKY_HORIZON[0] - SKY_TOP[0]) * t)
            g = int(SKY_TOP[1] + (SKY_HORIZON[1] - SKY_TOP[1]) * t)
            r = int(SKY_TOP[2] + (SKY_HORIZON[2] - SKY_TOP[2]) * t)
            img[y, pw:W - pw] = (b, g, r)

        # Ground strip just below horizon
        ground_start = int(panel_y * 0.78)
        for y in range(ground_start, panel_y):
            t = (y - ground_start) / (panel_y - ground_start)
            b = int(40  + 20 * (1 - t))
            g = int(100 + 30 * (1 - t))
            r = int(50  + 20 * (1 - t))
            img[y, pw:W - pw] = (b, g, r)

        # Horizon line
        cv2.line(img, (pw, ground_start), (W - pw, ground_start),
                 (160, 200, 220), 1)

        # ── Windshield frame (outer bezel) ────────────────────────────────
        cv2.rectangle(img, (pw, 0), (W - pw, panel_y), (0, 0, 0), 2)

        # Central windshield divider
        div_x = W // 2
        cv2.rectangle(img, (div_x - 7, 0), (div_x + 7, panel_y),
                      PILLAR_CLR, -1)
        cv2.line(img, (div_x, 0), (div_x, panel_y), (55, 58, 63), 1)

        # ── Left / right pillars ──────────────────────────────────────────
        for x0, x1 in [(0, pw), (W - pw, W)]:
            cv2.rectangle(img, (x0, 0), (x1, H), PILLAR_CLR, -1)
            # Highlight strip
            hx = x0 + 2 if x0 == 0 else x1 - 3
            cv2.line(img, (hx, 0), (hx, H), (62, 65, 70), 1)

        # ── Glareshield ───────────────────────────────────────────────────
        cv2.rectangle(img, (0, glare_y), (W, panel_top), GLARESHIELD, -1)

        # FCU (autopilot bar) in glareshield – simplified
        fcu_x1, fcu_x2 = W // 2 - 280, W // 2 + 280
        fcu_y1, fcu_y2 = glare_y + 4, panel_top - 3
        cv2.rectangle(img, (fcu_x1, fcu_y1), (fcu_x2, fcu_y2),
                      (35, 35, 38), -1)
        cv2.rectangle(img, (fcu_x1, fcu_y1), (fcu_x2, fcu_y2),
                      (70, 70, 75), 1)
        # Knobs on FCU
        for kx in [fcu_x1 + 40, fcu_x1 + 130, W // 2, fcu_x2 - 130, fcu_x2 - 40]:
            ky = (fcu_y1 + fcu_y2) // 2
            cv2.circle(img, (kx, ky), 7, (60, 60, 65), -1)
            cv2.circle(img, (kx, ky), 7, (85, 85, 90), 1)

        # ── Instrument panel base ─────────────────────────────────────────
        cv2.rectangle(img, (0, panel_top), (W, H), PANEL_CLR, -1)

        # Subtle horizontal stripe textures
        for y in range(panel_top, H, 18):
            cv2.line(img, (0, y), (W, y), STRIPE_CLR, 1)

        # ── PFD (Primary Flight Display) ──────────────────────────────────
        pfd_x1, pfd_y1 = pw + 10, panel_top + 8
        pfd_x2, pfd_y2 = pw + 310, H - 14
        _draw_display(img, pfd_x1, pfd_y1, pfd_x2, pfd_y2, "PFD")

        # Attitude indicator
        cx, cy = (pfd_x1 + pfd_x2) // 2, (pfd_y1 + pfd_y2) // 2
        r_adi  = min((pfd_x2 - pfd_x1), (pfd_y2 - pfd_y1)) // 2 - 20
        # Sky half
        cv2.ellipse(img, (cx, cy), (r_adi, r_adi), 0, 180, 360,
                    (160, 120, 60), -1)
        # Ground half
        cv2.ellipse(img, (cx, cy), (r_adi, r_adi), 0, 0, 180,
                    (60, 100, 160), -1)
        cv2.circle(img, (cx, cy), r_adi, (80, 80, 82), 2, cv2.LINE_AA)
        # Horizon line
        cv2.line(img, (cx - r_adi, cy), (cx + r_adi, cy), WHITE, 1)
        # Aircraft symbol
        cv2.line(img, (cx - 24, cy), (cx - 8, cy), (200, 200, 0), 2)
        cv2.line(img, (cx + 8, cy), (cx + 24, cy), (200, 200, 0), 2)
        cv2.circle(img, (cx, cy), 4, (200, 200, 0), -1)

        # ── ND (Navigation Display) ───────────────────────────────────────
        nd_x1, nd_y1 = pw + 325, panel_top + 8
        nd_x2, nd_y2 = pw + 625, H - 14
        _draw_display(img, nd_x1, nd_y1, nd_x2, nd_y2, "ND")

        # Compass arc
        nd_cx, nd_cy = (nd_x1 + nd_x2) // 2, (nd_y1 + nd_y2) // 2
        nd_r = min((nd_x2 - nd_x1), (nd_y2 - nd_y1)) // 2 - 20
        cv2.circle(img, (nd_cx, nd_cy), nd_r, (55, 55, 60), 1, cv2.LINE_AA)
        # Heading ticks
        for deg in range(0, 360, 30):
            rad   = math.radians(deg - 90)
            ix    = nd_cx + int((nd_r - 10) * math.cos(rad))
            iy    = nd_cy + int((nd_r - 10) * math.sin(rad))
            ox    = nd_cx + int(nd_r * math.cos(rad))
            oy    = nd_cy + int(nd_r * math.sin(rad))
            cv2.line(img, (ix, iy), (ox, oy), (120, 120, 130), 1)
        # Aircraft pointer
        cv2.arrowedLine(img, (nd_cx, nd_cy + 20), (nd_cx, nd_cy - 30),
                        (0, 220, 0), 2, tipLength=0.3)

        # ── Engine / ECAM display ─────────────────────────────────────────
        eng_x1, eng_y1 = pw + 640, panel_top + 8
        eng_x2, eng_y2 = W - pw - 260, (panel_top + H) // 2 - 4
        _draw_display(img, eng_x1, eng_y1, eng_x2, eng_y2, "ENG")
        _draw_n1_gauges(img, eng_x1, eng_y1, eng_x2, eng_y2)

        # ── Lower ECAM ────────────────────────────────────────────────────
        lec_x1, lec_y1 = pw + 640, (panel_top + H) // 2 + 4
        lec_x2, lec_y2 = W - pw - 260, H - 14
        _draw_display(img, lec_x1, lec_y1, lec_x2, lec_y2, "SYS")
        _draw_sys_page(img, lec_x1, lec_y1, lec_x2, lec_y2)

        # ── MFD / MCDU panel (right) ──────────────────────────────────────
        mfd_x1, mfd_y1 = W - pw - 255, panel_top + 8
        mfd_x2, mfd_y2 = W - pw - 10, H - 14
        _draw_display(img, mfd_x1, mfd_y1, mfd_x2, mfd_y2, "MCDU")
        _draw_mcdu_keys(img, mfd_x1, mfd_y1, mfd_x2, mfd_y2)

        # ── Throttle quadrant area ────────────────────────────────────────
        # The throttles are between ND and ENG display as a raised console
        tq_x1, tq_y1 = pw + 628, panel_top + 60
        tq_x2, tq_y2 = pw + 638, H - 14
        cv2.rectangle(img, (tq_x1, tq_y1), (tq_x2, tq_y2),
                      (50, 50, 55), -1)
        # Throttle levers
        for tx in [tq_x1 - 14, tq_x1 + 6]:
            cv2.rectangle(img, (tx, tq_y1 + 20), (tx + 10, tq_y2 - 20),
                          (65, 65, 68), -1)
            cv2.rectangle(img, (tx, tq_y1 + 20), (tx + 10, tq_y1 + 80),
                          AMBER, -1)   # thrust lever handle

        # ── Centre pedestal (lower between seats) ─────────────────────────
        ped_x1, ped_x2 = W // 2 - 60, W // 2 + 60
        cv2.rectangle(img, (ped_x1, panel_top + 4), (ped_x2, H),
                      (32, 32, 35), -1)
        cv2.rectangle(img, (ped_x1, panel_top + 4), (ped_x2, H),
                      (55, 55, 58), 1)

        return img


# ── Shared drawing utilities ─────────────────────────────────────────────────

def _draw_display(img: np.ndarray,
                  x1: int, y1: int, x2: int, y2: int,
                  label: str) -> None:
    """Draw a generic MFD screen bezel + dark face."""
    # Bezel
    cv2.rectangle(img, (x1, y1), (x2, y2), BEZEL_CLR, -1)
    # Screen face
    pad = 4
    cv2.rectangle(img, (x1 + pad, y1 + pad),
                  (x2 - pad, y2 - pad), GAUGE_FACE, -1)
    # Label
    cv2.putText(img, label, (x1 + pad + 4, y1 + pad + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 85), 1,
                cv2.LINE_AA)


def _draw_n1_gauges(img: np.ndarray,
                    x1: int, y1: int, x2: int, y2: int) -> None:
    """Draw two simplified N1 percentage arcs for ENG display."""
    cx1 = x1 + (x2 - x1) // 3
    cx2 = x1 + 2 * (x2 - x1) // 3
    cy  = (y1 + y2) // 2 - 5
    r   = min((x2 - x1) // 5, (y2 - y1) // 3)

    for cx, n1 in [(cx1, 82), (cx2, 84)]:
        # Background arc
        cv2.ellipse(img, (cx, cy), (r, r), -210, 0, 240,
                    (50, 50, 55), 3, cv2.LINE_AA)
        # N1 value arc
        angle = int(n1 / 100 * 240)
        cv2.ellipse(img, (cx, cy), (r, r), -210, 0, angle,
                    GREEN_CLR, 3, cv2.LINE_AA)
        # N1 text
        cv2.putText(img, f"{n1}%", (cx - 15, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, GREEN_CLR, 1,
                    cv2.LINE_AA)
        cv2.putText(img, "N1", (cx - 8, cy + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (160, 160, 160), 1,
                    cv2.LINE_AA)


def _draw_sys_page(img: np.ndarray,
                   x1: int, y1: int, x2: int, y2: int) -> None:
    """Very simplified ECAM SYS page (fuel, hyd levels)."""
    items = [("FUEL", "14.2 T", GREEN_CLR),
             ("HYD",  "3000 PSI", GREEN_CLR),
             ("APU",  "OFF", (120, 120, 130))]
    sy = y1 + 22
    sx = x1 + 10
    for name, val, color in items:
        cv2.putText(img, f"{name:<6}{val}", (sx, sy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)
        sy += 18


def _draw_mcdu_keys(img: np.ndarray,
                    x1: int, y1: int, x2: int, y2: int) -> None:
    """Stub MCDU key grid."""
    rows, cols = 5, 3
    key_w = (x2 - x1 - 24) // cols
    key_h = 20
    start_y = y1 + (y2 - y1) // 2
    for r in range(rows):
        for c in range(cols):
            kx = x1 + 12 + c * key_w
            ky = start_y + r * (key_h + 4)
            cv2.rectangle(img, (kx, ky), (kx + key_w - 4, ky + key_h),
                          (45, 45, 50), -1)
            cv2.rectangle(img, (kx, ky), (kx + key_w - 4, ky + key_h),
                          (65, 65, 70), 1)
