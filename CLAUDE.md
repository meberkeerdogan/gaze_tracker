# CLAUDE.md – Persistent Instructions for Claude Code

This file is read automatically at the start of every session.
It tells Claude everything needed to work on this project correctly from the first message.

---

## Project Identity

**Pilot Gaze Tracker** — a real-time eye-tracking application that measures how long
a pilot looks inside vs. outside a simulated cockpit. It runs from a standard webcam,
no special hardware required.

- **Language:** Python 3.13
- **Platform:** Windows (Git Bash / MINGW64)
- **Virtual environment:** `venv/` at project root — always use `venv/Scripts/python.exe`
- **Entry point:** `python src/main.py`

---

## Stack and Installed Versions

| Package | Version | Purpose |
|---------|---------|---------|
| mediapipe | 0.10.32 | Face landmark + iris detection |
| opencv-python | 4.13 | Camera capture, image drawing, display |
| numpy | 2.4.2 | All numerical math and array operations |
| matplotlib | 3.10 | Post-flight debrief charts |

---

## Project Structure

```
gaze_tracker/
  CLAUDE.md              <- this file
  README.md              <- user-facing docs
  LEARN.md               <- deep technical guide for learners
  requirements.txt
  setup.sh               <- one-shot venv + pip install
  venv/                  <- virtual environment (do not commit)
  assets/
    face_landmarker.task <- MediaPipe model, auto-downloaded on first run (~3.5 MB)
  logs/                  <- session JSON files, screenshots, calibration.npz
  src/
    config.py            <- ALL constants live here, nothing hardcoded elsewhere
    eye_tracker.py       <- MediaPipe wrapper -> EyeTrackingResult
    gaze_estimator.py    <- EyeTrackingResult -> GazePoint + zone classification
    calibration.py       <- interactive 9-point calibration, saves calibration.npz
    cockpit_display.py   <- procedural cockpit renderer + HUD compositor
    session_manager.py   <- per-frame recording, running stats, JSON export
    debrief.py           <- matplotlib post-flight analysis window
    main.py              <- argparse CLI, main loop, orchestrates all modules
```

---

## Architecture Rules

### Data flow (strictly one direction)

```
EyeTracker -> GazeEstimator -> SessionManager
                           -> CockpitDisplay
```

- `eye_tracker.py` knows nothing about zones, screens, or sessions
- `gaze_estimator.py` knows nothing about sessions or display
- `session_manager.py` knows nothing about display
- `cockpit_display.py` knows nothing about sessions
- Only `main.py` holds references to all components and wires them together

### Single source of truth

Every constant — colours, thresholds, landmark indices, file paths — lives in `src/config.py`.
No magic numbers anywhere else. When changing a value, change it in `config.py` only.

### Pre-rendered background

`CockpitDisplay` draws the cockpit **once** in `__init__` and caches it.
`get_background()` returns a copy. Use this copy as the base for calibration rendering too.

---

## Critical Technical Rules

### 1. MediaPipe — Tasks API only

`mp.solutions` was **removed** in MediaPipe 0.10.x. Never use it.
Always use the Tasks API:

```python
from mediapipe.tasks import python as tasks_python
from mediapipe.tasks.python import vision as tasks_vision

options = tasks_vision.FaceLandmarkerOptions(
    base_options=tasks_python.BaseOptions(model_asset_path=path), ...)
landmarker = tasks_vision.FaceLandmarker.create_from_options(options)

mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
result   = landmarker.detect(mp_image)
```

`mp.Image` and `mp.ImageFormat` still work at the top-level `mediapipe` namespace.

### 2. Colour format — BGR not RGB

OpenCV uses BGR. All colours in `config.py` are `(Blue, Green, Red)`.
MediaPipe needs RGB — always convert before passing to it:
```python
rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
```

### 3. Coordinate system — normalised 0-1

All gaze positions, zone thresholds, and calibration points are stored normalised (0.0 – 1.0).
`y=0` is top of screen, `y=1` is bottom.
Convert to pixels only at draw time: `px = int(norm * dimension)`.

### 4. Camera frame must be flipped — in BOTH main.py and calibration.py

In `main.py` the frame is flipped horizontally before processing:
```python
cam_frame = cv2.flip(cam_frame, 1)
```
`calibration.py`'s inner capture loop **also flips** before calling `self._tracker.process()`:
```python
cam_frame = cv2.flip(cam_frame, 1)   # must match main.py
eye_data  = self._tracker.process(cam_frame)
```
Both must use identical pre-processing. If calibration collects on a non-flipped frame
while inference uses a flipped frame, the iris offset_x sign is reversed and the
calibrated model will invert left/right gaze direction.

### 5. No Unicode in print statements

Windows console (cp1252) cannot encode `→`, `–`, `…` etc.
Use ASCII equivalents: `->`, `-`, `...`.

### 6. Matplotlib backend — graceful fallback

Never hardcode `matplotlib.use("TkAgg")`. Use the fallback loop in `debrief.py`:
```python
for _backend in ("TkAgg", "Qt5Agg", "WXAgg", "Agg"):
    try:
        matplotlib.use(_backend)
        break
    except Exception:
        continue
```

### 7. MediaPipe debug overlay — no protobufs

`draw_debug_overlay` in `eye_tracker.py` must NOT import
`mediapipe.framework.formats.landmark_pb2` — it is unreliable across versions.
Draw the face contour manually using a list of landmark indices instead.

---

## Zone Classification

```
y < 0.57   -> ZONE_OUTSIDE  ("OUTSIDE")
0.57-0.62  -> ZONE_UNKNOWN  (glareshield dead-band, hysteresis applied)
y > 0.62   -> ZONE_INSIDE   ("INSIDE")
```

Controlled by `OUTSIDE_Y_MAX = 0.57` and `INSIDE_Y_MIN = 0.62` in `config.py`.
These are **decoupled** from the cockpit visual layout — `PANEL_START_NORM = 0.58` still
drives where the instrument panel is drawn, but zone detection boundaries are tuned
independently to account for webcam iris tracking limitations.

**Hysteresis:** when gaze_y is in the dead-band (0.57–0.62), `_classify()` inherits the
previous clear zone (OUTSIDE or INSIDE) rather than snapping to UNKNOWN. This prevents
the gaze cross from sticking at the boundary during small head movements.

---

## Key Landmark Indices (MediaPipe Face Landmarker, 478 total)

| Constant | Index | Meaning |
|----------|-------|---------|
| `RIGHT_IRIS` | 468-472 | Right iris: centre, right, bottom, left, top |
| `LEFT_IRIS` | 473-477 | Left iris: centre, right, bottom, left, top |
| `RIGHT_EYE_OUTER` | 33 | Right eye lateral corner |
| `RIGHT_EYE_INNER` | 133 | Right eye medial corner (near nose) |
| `LEFT_EYE_INNER` | 362 | Left eye medial corner |
| `LEFT_EYE_OUTER` | 263 | Left eye lateral corner |
| `RIGHT_EYE_TOP_LID` | 160,158 | Right upper eyelid (used to compute iris_y_in_eye) |
| `RIGHT_EYE_BOT_LID` | 153,144 | Right lower eyelid |
| `LEFT_EYE_TOP_LID` | 387,385 | Left upper eyelid |
| `LEFT_EYE_BOT_LID` | 373,380 | Left lower eyelid |
| `HEAD_POSE_IDS` | 1,152,33,263,61,291 | Nose, chin, eye corners, mouth corners (for solvePnP) |

---

## Gaze Estimation Modes

**Calibrated (preferred):** polynomial fit on iris position
```
features = [1, ix, iy, ix*iy, ix², iy²]
screen_x  = dot(coef_x, features)
screen_y  = dot(coef_y, features)
```
Calibration file: `logs/calibration.npz` — loaded automatically at startup.

**Uncalibrated (fallback):** head pose + iris heuristic
```
gaze_x = 0.5 + (yaw_deg / 40.0) * 0.5
gaze_x += mean(+iris.offset_x) * 0.35   # frame is pre-flipped: +offset_x = gaze right

pose_y     = 0.5 - (pitch_deg / 30.0) * 0.5
iris_gaze_y = clip((mean(iris_y_in_eye) - 0.25) / 0.50, 0, 1)  # maps [0.25,0.75] -> [0,1]
gaze_y     = 0.70 * iris_gaze_y + 0.30 * pose_y
```
`iris_y_in_eye` is the iris centre position within the eye opening (0 = top lid, 0.5 = centre,
1 = bottom lid). It is more reliable than raw camera-frame y for vertical gaze.

**Smoothing pipeline** (applied every frame after raw gaze is computed):
```
dx = clip(raw_x - smooth_x, -GAZE_MAX_JUMP, +GAZE_MAX_JUMP)   # velocity clamp
dy = clip(raw_y - smooth_y, -GAZE_MAX_JUMP, +GAZE_MAX_JUMP)
if abs(dx) < GAZE_DEADZONE: dx = 0   # suppress micro-jitter
if abs(dy) < GAZE_DEADZONE: dy = 0
smooth_x = GAZE_SMOOTH_ALPHA * smooth_x + (1 - GAZE_SMOOTH_ALPHA) * (smooth_x + dx)
smooth_y = GAZE_SMOOTH_ALPHA * smooth_y + (1 - GAZE_SMOOTH_ALPHA) * (smooth_y + dy)
```
Key constants: `GAZE_SMOOTH_ALPHA = 0.82`, `GAZE_DEADZONE = 0.022`, `GAZE_MAX_JUMP = 0.09`.

---

## Session Data

Every frame that has a valid non-blink gaze is appended as a `GazeEvent` to
`session._events` (a list of dataclasses). On session end, `session.save()` writes:
```
logs/session_<YYYYMMDD_HHMMSS>.json
```

Stats are always live — `session.get_stats()` can be called any time during the session.
The in-progress zone streak is included in stats even before it closes.

---

## Running the Project

```bash
# Activate venv (Git Bash on Windows)
source venv/Scripts/activate

# Debug mode (shows gaze dot + camera inset) – opens fullscreen by default
python src/main.py --mode debug

# Test mode (clean cockpit, debrief shown at end)
python src/main.py --mode test

# With calibration at startup
python src/main.py --mode test --calibrate

# Skip auto-loading saved calibration
python src/main.py --no-calib

# Different camera
python src/main.py --camera 1

# Named session
python src/main.py --session "flight_01"

# Open in a resizable window instead of fullscreen
python src/main.py --windowed
```

**Keyboard shortcuts at runtime:**
`Q`/`ESC` quit · `P` pause · `D` toggle debug · `C` calibrate · `R` reset calib · `S` screenshot

---

## Testing After Any Change

Always run this after editing source files:

```bash
# Syntax check all files
for f in src/*.py; do venv/Scripts/python.exe -m py_compile "$f" && echo "OK $f"; done

# Import check
venv/Scripts/python.exe -c "
import sys; sys.path.insert(0,'.')
from src.config import *
from src.eye_tracker import EyeTracker
from src.gaze_estimator import GazeEstimator
from src.cockpit_display import CockpitDisplay
from src.session_manager import SessionManager
from src.calibration import Calibrator
print('All imports OK')
"

# Render smoke test (no camera needed)
venv/Scripts/python.exe -c "
import sys, cv2; sys.path.insert(0,'.')
from src.cockpit_display import CockpitDisplay
bg = CockpitDisplay().get_background()
assert bg.shape == (720, 1280, 3), f'Bad shape: {bg.shape}'
print('Render OK:', bg.shape)
"
```

---

## What NOT to Do

- Do not use `mp.solutions.*` — it does not exist in MediaPipe 0.10.x
- Do not hardcode pixel values — use normalised coords and derive pixels via `config.py`
- Do not put constants in any file other than `config.py`
- Do not import `mediapipe.framework.formats.landmark_pb2` — not stable across versions
- Do not add Unicode symbols (`→`, `…`, `–`) to `print()` statements — Windows cp1252 breaks
- Do not commit the `venv/` folder or `assets/face_landmarker.task` (auto-generated)
- Do not add `matplotlib.use(...)` outside of the fallback loop in `debrief.py`
- Do not skip `cv2.flip(cam_frame, 1)` — gaze direction will be backwards without it

---

## Where to Go to Change Things

| What you want to change | File | What to edit |
|------------------------|------|--------------|
| Zone detect boundaries | `config.py` | `OUTSIDE_Y_MAX`, `INSIDE_Y_MIN` (decoupled from cockpit layout) |
| Cockpit panel position | `config.py` | `PANEL_START_NORM` (visual layout only) |
| Display resolution | `config.py` | `DISPLAY_WIDTH`, `DISPLAY_HEIGHT` |
| Camera device | `config.py` | `DEFAULT_CAMERA_INDEX` |
| Blink sensitivity | `config.py` | `BLINK_EAR_THRESHOLD` |
| Gaze smoothing | `config.py` | `GAZE_SMOOTH_ALPHA` |
| Jitter suppression | `config.py` | `GAZE_DEADZONE`, `GAZE_MAX_JUMP` |
| Calibration timing | `config.py` | `CALIB_DWELL_SEC` (3.0 s), `CALIB_SETTLE_SEC` (0.7 s) |
| Calibration points | `config.py` | `CALIB_POINTS` list |
| Cockpit visual layout | `cockpit_display.py` | `_build_cockpit()` |
| Gaze-to-zone logic | `gaze_estimator.py` | `_classify()` |
| What is recorded | `session_manager.py` | `GazeEvent` dataclass + `update()` |
| Debrief charts | `debrief.py` | `_draw_pie()`, `_draw_timeline()`, `_draw_heatmap()`, `_draw_stats_table()` |
| CLI flags | `main.py` | `parse_args()` |
