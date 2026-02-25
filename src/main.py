"""
main.py – Entry point for the Pilot Gaze Tracker.

Usage examples:
    python src/main.py                        # debug mode, camera 0
    python src/main.py --mode debug           # explicit debug mode
    python src/main.py --mode test            # test (clean) mode
    python src/main.py --mode test --calibrate
    python src/main.py --camera 1             # use camera index 1
    python src/main.py --help

Keyboard shortcuts (while tracker window is focused):
    Q / ESC  – End session (test mode shows debrief)
    P        – Pause / resume
    D        – Toggle debug overlay
    C        – Run calibration
    R        – Reset calibration
    S        – Save screenshot to logs/
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import asdict
from typing import Optional

import cv2

# ── Allow running as `python src/main.py` from project root ──────────────────
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config     import DISPLAY_WIDTH, DISPLAY_HEIGHT, WINDOW_TITLE, LOGS_DIR
from src.eye_tracker     import EyeTracker
from src.gaze_estimator  import GazeEstimator
from src.cockpit_display import CockpitDisplay
from src.calibration     import Calibrator
from src.session_manager import SessionManager
from src.debrief         import show_debrief_from_stats


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="pilot-gaze-tracker",
        description="Pilot eye-gaze tracker – measures time inside/outside cockpit.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n")[1],   # print the keyboard-shortcut block
    )
    p.add_argument("--mode",      choices=["debug", "test"], default="debug",
                   help="debug = show gaze overlay; test = clean run (default: debug)")
    p.add_argument("--camera",    type=int, default=0,
                   help="OpenCV camera device index (default: 0)")
    p.add_argument("--calibrate", action="store_true",
                   help="Run calibration at startup")
    p.add_argument("--no-calib",  action="store_true",
                   help="Skip auto-loading saved calibration")
    p.add_argument("--session",   default="",
                   help="Session name / label (used in log filename)")
    p.add_argument("--windowed", action="store_true",
                   help="Open in a resizable window instead of fullscreen")
    return p.parse_args()


# ─── Camera helper ───────────────────────────────────────────────────────────

def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)   # fallback – no DirectShow
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {index}.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


# ─── Main loop ───────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    debug_mode = (args.mode == "debug")

    print("=" * 58)
    print("  PILOT GAZE TRACKER")
    print(f"  Mode   : {'DEBUG (gaze visible)' if debug_mode else 'TEST  (silent recording)'}")
    print(f"  Camera : {args.camera}")
    print("=" * 58)
    print("  Opening camera...")

    cap = open_camera(args.camera)

    print("  Initialising face-mesh tracker...")
    eye_tracker    = EyeTracker()
    gaze_estimator = GazeEstimator()

    if args.no_calib:
        gaze_estimator.reset_calibration()

    print("  Building cockpit display...")
    cockpit        = CockpitDisplay()
    session        = SessionManager(mode=args.mode, session_name=args.session)

    # ── Window setup ──────────────────────────────────────────────────────
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    if args.windowed:
        cv2.resizeWindow(WINDOW_TITLE, DISPLAY_WIDTH, DISPLAY_HEIGHT)
    else:
        cv2.setWindowProperty(WINDOW_TITLE,
                              cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN)

    # ── Optional startup calibration ──────────────────────────────────────
    if args.calibrate:
        print("  Starting calibration...")
        calibrator = Calibrator(eye_tracker, gaze_estimator,
                                cockpit.get_background())
        ok = calibrator.run(cap, WINDOW_TITLE)
        if ok:
            print("  Calibration successful.")
        else:
            print("  Calibration skipped / aborted.")
        # Restore fullscreen after calibration (calibration renders its own frames)
        if not args.windowed:
            cv2.setWindowProperty(WINDOW_TITLE,
                                  cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(WINDOW_TITLE, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    calib_status = gaze_estimator.is_calibrated
    print(f"  Calibration : {'LOADED' if calib_status else 'NONE (heuristic mode)'}")
    print()
    print("  Session running.  Keys: Q=quit  P=pause  D=debug  C=calibrate")
    print()

    # ── State ─────────────────────────────────────────────────────────────
    paused        = False
    show_debug    = debug_mode
    prev_frame_t  = time.time()

    # ── Main loop ─────────────────────────────────────────────────────────
    while True:
        ret, cam_frame = cap.read()
        if not ret:
            print("[WARN] Camera frame dropped.")
            time.sleep(0.01)
            continue

        # Flip horizontally so the image behaves like a mirror
        # (person moves right -> gaze moves right in image)
        cam_frame = cv2.flip(cam_frame, 1)

        if not paused:
            eye_data = eye_tracker.process(cam_frame)
            gaze     = gaze_estimator.estimate(eye_data)
            session.update(gaze)

            # Annotate camera frame for debug inset
            if show_debug:
                cam_annotated = eye_tracker.draw_debug_overlay(cam_frame, eye_data)
            else:
                cam_annotated = None
        else:
            gaze          = None
            cam_annotated = None

        stats      = session.get_stats(calibrated=gaze_estimator.is_calibrated)
        stats_dict = asdict(stats)

        frame = cockpit.render(
            gaze          = gaze if not paused else None,
            debug         = show_debug,
            cam_frame     = cam_annotated if show_debug else None,
            session_stats = stats_dict,
            paused        = paused,
        )

        cv2.imshow(WINDOW_TITLE, frame)

        # ── Keyboard handling ──────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):          # Q or ESC -> end session
            break

        elif key == ord("p"):              # P -> pause / resume
            paused = not paused
            print(f"  {'PAUSED' if paused else 'RESUMED'}")

        elif key == ord("d"):              # D -> toggle debug overlay
            show_debug = not show_debug
            print(f"  Debug overlay {'ON' if show_debug else 'OFF'}")

        elif key == ord("c"):              # C -> calibrate
            calibrator = Calibrator(eye_tracker, gaze_estimator,
                                    cockpit.get_background())
            ok = calibrator.run(cap, WINDOW_TITLE)
            print(f"  Calibration {'OK' if ok else 'aborted'}")
            # Restore fullscreen (or windowed) after calibration
            if not args.windowed:
                cv2.setWindowProperty(WINDOW_TITLE,
                                      cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN)
            else:
                cv2.resizeWindow(WINDOW_TITLE, DISPLAY_WIDTH, DISPLAY_HEIGHT)

        elif key == ord("r"):              # R -> reset calibration
            gaze_estimator.reset_calibration()
            print("  Calibration reset.")

        elif key == ord("s"):              # S -> screenshot
            _save_screenshot(frame)

    # ── Cleanup ───────────────────────────────────────────────────────────
    cap.release()
    eye_tracker.release()
    cv2.destroyAllWindows()

    print("\n  Session ended.")
    final_stats = session.get_stats(calibrated=gaze_estimator.is_calibrated)
    log_path    = session.save()
    print(f"  Log saved: {log_path}")
    _print_summary(final_stats)

    # ── Debrief (always shown – in test mode as the primary output) ───────
    print("\n  Opening debrief window…  (close it to exit)")
    events = [asdict(e) for e in session._events]
    show_debrief_from_stats(asdict(final_stats),
                             session_id=session._session_name,
                             events=events)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _print_summary(stats) -> None:
    d = stats.elapsed_sec
    print(f"\n  ── Flight Summary ────────────────────────────────")
    print(f"  Duration         : {int(d)//60:02d}:{int(d)%60:02d}")
    print(f"  Outside cockpit  : {stats.outside_sec:.1f}s  ({stats.outside_pct:.1f}%)")
    print(f"  Inside cockpit   : {stats.inside_sec:.1f}s  ({stats.inside_pct:.1f}%)")
    print(f"  Transitions      : {stats.transitions}")
    print(f"  Blinks detected  : {stats.blink_count}")
    print(f"  Max outside fix  : {stats.max_outside_fixation_sec:.1f}s")
    print(f"  Max inside fix   : {stats.max_inside_fixation_sec:.1f}s")
    print(f"  ─────────────────────────────────────────────────")


def _save_screenshot(frame) -> None:
    import datetime
    os.makedirs(LOGS_DIR, exist_ok=True)
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(LOGS_DIR, f"screenshot_{ts}.png")
    cv2.imwrite(path, frame)
    print(f"  Screenshot saved: {path}")


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
