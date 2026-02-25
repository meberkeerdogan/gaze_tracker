# Pilot Gaze Tracker

A real-time eye-tracking application that measures how much time a pilot spends looking **inside the cockpit** (instrument panel) versus **outside the cockpit** (windshield / horizon). After the session ends a full debrief is shown with charts and statistics.

---

## Features

- **Real-time iris tracking** via MediaPipe Face Landmarker (no special hardware – works with any webcam)
- **Fullscreen by default** – opens maximised; use `--windowed` for a resizable window
- **Two operating modes**
  - `debug` – live gaze dot, zone highlights, camera inset, and HUD stats visible on screen
  - `test` – clean cockpit view with no visual feedback; full debrief shown after the session
- **Interactive 9-point calibration** for accurate screen-gaze mapping (optional but recommended)
- **Head-movement-invariant gaze features** – vertical gaze uses iris position within the eye opening (`iris_y_in_eye`) rather than raw camera coordinates, improving accuracy as the head moves
- **Blink detection** using Eye Aspect Ratio (EAR) – blinks are excluded from gaze data
- **Head-pose estimation** (yaw + pitch via solvePnP) combined with iris offset for gaze direction
- **Session recording** – every gaze event saved to a timestamped JSON file in `logs/`
- **Post-flight debrief** window (matplotlib) with:
  - Pie chart – inside vs outside time breakdown
  - Colour timeline – zone history over the full session
  - 2-D gaze heatmap – density plot of where the pilot looked
  - Statistics table – durations, transition rate, max fixation times, blink count

---

## Requirements

| Dependency | Version |
|---|---|
| Python | 3.10 + |
| mediapipe | 0.10.0 + |
| opencv-python | 4.8.0 + |
| numpy | 1.24.0 + |
| matplotlib | 3.7.0 + |

A webcam accessible at device index `0` (configurable with `--camera`).

---

## Installation

```bash
# 1. Clone or download the project
cd gaze_tracker

# 2. Run the setup script (creates venv + installs all dependencies)
bash setup.sh

# 3. Activate the virtual environment
source venv/Scripts/activate   # Windows (Git Bash / MINGW)
# source venv/bin/activate     # macOS / Linux
```

> **First run:** the face landmarker model (~3.5 MB) is downloaded automatically to `assets/face_landmarker.task`. An internet connection is required only once.

---

## Usage

```bash
# Debug mode – see gaze dot and camera feed in real time (fullscreen)
python src/main.py --mode debug

# Test mode – clean cockpit, debrief shown after session ends
python src/main.py --mode test

# Run calibration before the session (recommended for best accuracy)
python src/main.py --mode test --calibrate

# Open in a resizable window instead of fullscreen
python src/main.py --windowed

# Use a different camera
python src/main.py --camera 1

# Name the session (used in the log filename)
python src/main.py --mode test --session "flight_01"

# All options
python src/main.py --help
```

---

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `Q` / `ESC` | End session (shows debrief) |
| `P` | Pause / resume recording |
| `D` | Toggle debug overlay on/off |
| `C` | Run calibration mid-session |
| `R` | Reset calibration (fall back to heuristic mode) |
| `S` | Save screenshot to `logs/` |

---

## Calibration

Calibration maps raw iris positions to screen coordinates using a 9-point polynomial fit. Without calibration the system falls back to a head-pose heuristic (less accurate but functional).

**How it works:**
1. Press `C` during the session or pass `--calibrate` at startup
2. A dot appears at each of the 9 screen positions – look directly at it and hold still for ~3 seconds
3. The system waits 0.7 s for your eyes to settle, then collects data; outliers (>1.5 std dev) are rejected and the median is taken per point
4. After all points are collected the model is saved to `logs/calibration.npz` and loaded automatically on future runs

**Important:** the calibration window captures and flips the camera frame the same way the main tracker does, ensuring left/right direction is always consistent.

---

## Project Structure

```
gaze_tracker/
├── src/
│   ├── config.py           # All constants – display size, colors, zone thresholds
│   ├── eye_tracker.py      # MediaPipe Face Landmarker wrapper → EyeTrackingResult
│   ├── gaze_estimator.py   # Head-pose + iris offset → GazePoint (zone classification)
│   ├── calibration.py      # Interactive 9-point calibration procedure
│   ├── cockpit_display.py  # Procedural A320-style cockpit renderer + HUD compositor
│   ├── session_manager.py  # Per-frame gaze recording, running stats, JSON export
│   ├── debrief.py          # Post-flight matplotlib analysis window
│   └── main.py             # CLI entry point and main loop
├── assets/
│   └── face_landmarker.task   # Downloaded automatically on first run
├── logs/                      # Session JSON files, screenshots, calibration.npz
├── requirements.txt
└── setup.sh
```

---

## How Gaze Zones Work

The cockpit window is divided into two zones based on the normalised vertical gaze position (0 = top, 1 = bottom):

```
┌──────────────────────────────────────┐
│                                      │  <- OUTSIDE COCKPIT
│         WINDSHIELD / SKY             │    (gaze_y < 0.57)
│                                      │
├──────────────────────────────────────┤  <- glareshield dead-band (0.57-0.62)
│  PFD  │  ND  │  ENG  │  SYS  │ MCDU │  <- INSIDE COCKPIT
│                                      │    (gaze_y > 0.62)
└──────────────────────────────────────┘
```

Within the dead-band, the previous clear zone is held (hysteresis) to prevent flickering
when the pilot's gaze crosses the boundary with small head movements.

Zone boundaries and all other tunable values live in `src/config.py`.

---

## Session Log Format

Each session is saved as `logs/session_<timestamp>.json`:

```json
{
  "session_id": "20240101_120000",
  "mode": "test",
  "duration_sec": 120.5,
  "statistics": {
    "outside_sec": 72.3,
    "inside_sec": 44.1,
    "outside_pct": 62.1,
    "inside_pct": 37.9,
    "transitions": 18,
    "blink_count": 42,
    "max_outside_fixation_sec": 8.4,
    "max_inside_fixation_sec": 3.2
  },
  "events": [
    { "timestamp": 0.033, "zone": "OUTSIDE", "gaze_x": 0.51, "gaze_y": 0.28, "confidence": 0.87, "is_blink": false },
    ...
  ]
}
```

---

## Accuracy Notes

- **With calibration** – gaze estimation is accurate to roughly ±3–5 % of screen width under normal lighting and stable head position.
- **Without calibration** – heuristic mode uses head yaw/pitch + `iris_y_in_eye` for vertical and iris offset_x for horizontal; usable for zone classification but less spatially precise.
- **Zone hysteresis** – the dead-band between OUTSIDE and INSIDE zones uses the previous zone to avoid rapid flicker when gaze is near the boundary.
- **Lighting** – avoid strong backlighting (window behind the pilot). A front-facing desk lamp significantly improves tracking reliability.
- **Camera placement** – mount the webcam at the top-centre of the display, as close to eye level as possible.

---

## Roadmap (Post-MVP)

- [ ] Export debrief as PDF report
- [ ] Multi-zone support (individual instrument identification)
- [ ] Video file input (analyse recorded footage offline)
- [ ] Fixation / saccade detection and classification
- [ ] Real-time audio cue when pilot fixates outside cockpit for too long
