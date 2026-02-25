# LEARN.md – Complete Technical Guide to the Pilot Gaze Tracker

This document explains **every technology, every library, every file, and every algorithm**
used in this project. It is written so that someone with basic Python knowledge can read it
from top to bottom and fully understand how the system works — and be able to build something
similar from scratch.

---

## Table of Contents

1. [What the Project Does](#1-what-the-project-does)
2. [How the Whole System Works – Big Picture](#2-how-the-whole-system-works--big-picture)
3. [Technologies and Libraries](#3-technologies-and-libraries)
4. [Key Concepts Explained Simply](#4-key-concepts-explained-simply)
5. [File-by-File Breakdown](#5-file-by-file-breakdown)
6. [Data Flow Through the Pipeline](#6-data-flow-through-the-pipeline)
7. [Key Algorithms Step-by-Step](#7-key-algorithms-step-by-step)
8. [How to Make Common Changes](#8-how-to-make-common-changes)
9. [Glossary](#9-glossary)

---

## 1. What the Project Does

A webcam watches the pilot's face while a simulated cockpit is shown on screen.
The system decides, for every frame of video, whether the pilot is looking at the
**instrument panel** (inside the cockpit) or through the **windshield** (outside the cockpit).
It records this over the entire flight session and shows a statistical debrief at the end.

There are two modes:

| Mode | What the pilot sees | Purpose |
|------|---------------------|---------|
| **debug** | Cockpit + a green dot showing gaze + a small camera inset | Testing and tuning the tracker |
| **test** | Just the clean cockpit, nothing else | Real evaluation sessions |

---

## 2. How the Whole System Works – Big Picture

Every ~33 milliseconds (30 times per second) this sequence happens:

```
Webcam
  |
  | BGR image frame (640×480 pixels)
  v
EyeTracker.process()
  |
  | EyeTrackingResult
  | (478 face landmarks, iris positions, EAR, head-pose points)
  v
GazeEstimator.estimate()
  |
  | GazePoint
  | (x=0.51, y=0.29, zone="OUTSIDE", confidence=0.87)
  v
SessionManager.update()          CockpitDisplay.render()
  |                                    |
  | accumulates time per zone          | composites cockpit + overlays
  v                                    v
  (logs/session_xxx.json)         cv2.imshow()  ->  screen

When session ends:
  SessionManager.save()  ->  JSON file
  show_debrief_from_stats()  ->  matplotlib window
```

---

## 3. Technologies and Libraries

### Python

The entire project is written in Python 3. Python is chosen because it has excellent
libraries for computer vision and machine learning and is easy to read.

Every `.py` file starts with:
```python
from __future__ import annotations
```
This allows writing type hints like `Optional[IrisInfo]` in a way that works on older
Python versions too.

### Virtual Environment (`venv`)

A virtual environment is a self-contained copy of Python with its own set of installed
packages. It means this project's dependencies don't interfere with other Python projects
on the same computer.

```
venv/              <- the virtual environment folder
  Scripts/python   <- Python interpreter used by this project
  Scripts/pip      <- Package installer for this project
  Lib/             <- All installed packages live here
```

Commands:
- **Create**: `python -m venv venv`
- **Activate (Windows)**: `source venv/Scripts/activate`
- **Install packages**: `pip install -r requirements.txt`

### MediaPipe (`mediapipe`)

**What it is:** A machine-learning library from Google for real-time perception tasks.
It includes pre-trained models for face detection, pose estimation, hand tracking, etc.

**What we use it for:** Detecting and tracking 478 points on a human face in every video frame.

**The model we use:** `face_landmarker.task` — a neural network that takes a camera image
and outputs the 3D position of 478 landmarks on the face (eyes, eyebrows, nose, lips, iris, etc.).

**Version note:** MediaPipe 0.10+ uses a new "Tasks API". The old `mp.solutions.face_mesh`
no longer exists. All code uses `mediapipe.tasks.python.vision.FaceLandmarker`.

Key classes from MediaPipe used in this project:
```python
from mediapipe.tasks import python as tasks_python
from mediapipe.tasks.python import vision as tasks_vision

# Create the detector
options = tasks_vision.FaceLandmarkerOptions(...)
landmarker = tasks_vision.FaceLandmarker.create_from_options(options)

# Run it on one frame
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
result   = landmarker.detect(mp_image)

# Access landmarks (list of 478 NormalizedLandmark objects)
landmarks = result.face_landmarks[0]
# Each landmark: landmark.x, landmark.y, landmark.z  (all 0.0 to 1.0)
```

### OpenCV (`cv2`)

**What it is:** Open Computer Vision — the most widely-used library for image and video
processing. It handles everything from reading webcam frames to drawing shapes on images.

**What we use it for:**
- Reading frames from the webcam (`cv2.VideoCapture`)
- Converting colour formats (`cv2.cvtColor`)
- Drawing on images: circles, lines, rectangles, text
- Displaying images in a window (`cv2.imshow`)
- Reading keyboard input (`cv2.waitKey`)
- Solving the head-pose problem (`cv2.solvePnP`, `cv2.Rodrigues`)
- Saving images to disk (`cv2.imwrite`)

**Important: OpenCV uses BGR, not RGB.**
Most of the world uses Red-Green-Blue (RGB) order.
OpenCV uses Blue-Green-Red (BGR). This is why the sky colour `(250, 230, 210)` in `config.py`
looks blue even though you might expect high B value to come last — in BGR, the first number IS blue.

```python
# Wrong: (255, 0, 0) in BGR = blue, not red
# Right: (0, 0, 255) in BGR = red

# Converting between them:
rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
```

**Coordinate system in OpenCV images:**
```
(0,0) ──── x increases ────> (width, 0)
  |
  y increases
  |
  v
(0, height)                (width, height)
```
So `y=0` is the TOP of the image, `y=height` is the BOTTOM.

### NumPy (`numpy`)

**What it is:** The standard library for numerical computing in Python.
It provides the `ndarray` (n-dimensional array) type, which is used for all
matrix/vector math in this project.

**What we use it for:**
- Storing all 478 face landmarks as a single array of shape `(478, 3)`
- Fast math: averaging positions, computing distances, matrix multiplication
- Fitting the calibration polynomial (`np.linalg.lstsq`)
- Saving/loading calibration data (`np.savez`, `np.load`)

```python
import numpy as np

# Example: store 478 face landmarks
lm = np.array([[p.x, p.y, p.z] for p in face_landmarks])
# lm.shape == (478, 3)
# lm[468] gives the right iris centre as [x, y, z]

# Example: get pixel coordinates of a landmark
h, w = 480, 640
px, py = int(lm[468][0] * w), int(lm[468][1] * h)
```

### Matplotlib (`matplotlib`)

**What it is:** The standard Python library for creating charts and plots.

**What we use it for:** The post-flight debrief window — pie chart, timeline, heatmap,
and statistics table.

**Important note:** Matplotlib needs a GUI backend to show a window. On different
operating systems, different backends are available (TkAgg, Qt5Agg, etc.).
The code tries them in order and falls back gracefully:
```python
for _backend in ("TkAgg", "Qt5Agg", "WXAgg", "Agg"):
    try:
        matplotlib.use(_backend)
        break
    except Exception:
        continue
```

---

## 4. Key Concepts Explained Simply

### 4.1 Face Landmarks

MediaPipe's face model divides the human face into 478 numbered points.
Think of it as placing 478 tiny numbered pins on a face.
Each pin has a position expressed as `(x, y, z)` where all values are between 0 and 1
(normalised to the image size).

```
Landmark 0  = somewhere on the face
Landmark 1  = nose tip
Landmark 33 = outer corner of right eye
Landmark 133= inner corner of right eye
...
Landmark 468= centre of right iris  <-- added by iris refinement
Landmark 473= centre of left iris
...
Landmark 477= top edge of left iris
```

All landmark indices are defined in `config.py` so they are easy to find and change.

### 4.2 Iris Tracking

The iris is the coloured ring of the eye. Its centre tells us where the eye is pointing
within the eye socket.

We use 5 landmarks per iris (indices 468-472 for right, 473-477 for left):
one at the centre and four around the edge (right, bottom, left, top).

To know *where in the eye socket* the iris is, we compare the iris centre
to the eye corners:

```
Eye socket:    [outer corner] ──── eye_width ──── [inner corner]
                     ^                                    ^
                 landmark 33                         landmark 133

Iris centre:   [iris_centre]  somewhere between the corners

iris_offset_x = (iris_centre_x - eye_centre_x) / eye_width
```

A `iris_offset_x` of `-0.3` means the iris is shifted 30% of the eye width towards the outer corner,
suggesting the person is looking to the side.

### 4.3 Eye Aspect Ratio (EAR) — Blink Detection

EAR is a number that describes how open the eye is.
When the eye is fully open, EAR is around 0.25–0.35.
When blinking, EAR drops below 0.18.

The formula uses 6 landmarks around each eye:
```
    P2 ─── P3
   /         \
P1             P4   (outer and inner corners)
   \         /
    P6 ─── P5

EAR = (distance(P2,P6) + distance(P3,P5)) / (2 × distance(P1,P4))
```

When the eye is wide open, the vertical distances (P2-P6 and P3-P5) are large relative
to the horizontal distance (P1-P4), giving a larger EAR.
When blinking, the vertical distances shrink to near zero.

Blinks are excluded from gaze recording because the iris position is not reliable
while the eye is closing.

### 4.4 Head Pose Estimation

Head pose tells us which direction the head is pointing — specifically:
- **Yaw** – rotating left or right (like shaking your head "no")
- **Pitch** – tilting up or down (like nodding "yes")
- **Roll** – tilting sideways (like a dog tilting its head)

We compute this using OpenCV's `solvePnP` function.
The idea: we know what 6 specific facial points look like in 3D on a "generic" face
(stored in `HEAD_POSE_3D` in `config.py`), and we can see where those same points appear
in the 2D camera image. From that mismatch, we can calculate how the face must be rotated.

```
Known 3D shape          Observed 2D positions          Solved rotation
(generic face model)    (from MediaPipe landmarks)      (yaw, pitch, roll)
      ↓                           ↓                            ↓
 HEAD_POSE_3D              head_pose_pts_2d           cv2.solvePnP(...)
```

### 4.5 Calibration

The problem: the same iris position in the camera image can correspond to different
gaze directions depending on where the person is sitting, how far away they are,
and the angle of the camera.

Calibration solves this by asking the pilot to look at 9 known points on screen
one by one. For each point, we record:
- The **target** (where on screen we know they're looking)
- The **iris position** in the camera image at that moment

After collecting all 9 pairs, we fit a mathematical function (polynomial) that maps
any future iris position to a screen position.

The function looks like this:
```
screen_x = c0 + c1*iris_x + c2*iris_y + c3*iris_x*iris_y + c4*iris_x² + c5*iris_y²
screen_y = d0 + d1*iris_x + d2*iris_y + d3*iris_x*iris_y + d4*iris_x² + d5*iris_y²
```

We find the best coefficients `c0..c5` and `d0..d5` using `numpy.linalg.lstsq`
(least-squares fitting). The result is saved to `logs/calibration.npz` and
loaded automatically next time.

### 4.6 Exponential Moving Average (EMA) Smoothing

Raw gaze points jump around a lot because of camera noise and small eye movements.
Smoothing averages recent values to get a steadier signal.

EMA formula:
```
smoothed = alpha × previous_smoothed + (1 - alpha) × new_raw_value
```

With `alpha = 0.82` (the value used here):
- 82% of the output is the previous value (memory)
- 18% is the new measurement (responsiveness)

Higher alpha = smoother but more laggy. Lower alpha = more responsive but jittery.

Two additional filters are applied on top of EMA to handle noisy cameras:
- **Deadzone** (`GAZE_DEADZONE = 0.022`): movements smaller than 2.2% of screen width are ignored completely, suppressing micro-jitter.
- **Velocity clamp** (`GAZE_MAX_JUMP = 0.09`): a single frame cannot move the gaze more than 9% of screen width, rejecting noise spikes from momentary landmark detection errors.

### 4.7 Zone Classification

After smoothing, the gaze point `(x, y)` is compared to fixed thresholds:

```
y = 0.0  (top of screen)
  |
  |  y < 0.57  →  OUTSIDE COCKPIT  (windshield / sky area)
  |
  |  0.57 < y < 0.62  →  UNKNOWN  (dead-band with hysteresis)
  |
  |  y > 0.62  →  INSIDE COCKPIT  (instrument panel)
  |
y = 1.0  (bottom of screen)
```

These thresholds are `OUTSIDE_Y_MAX = 0.57` and `INSIDE_Y_MIN = 0.62` in `config.py`.
They are deliberately wider than the physical glareshield gap: webcam iris tracking has
a limited vertical range, so the classification zone must be wider to stay reliable.
The cockpit visual layout (controlled by `PANEL_START_NORM = 0.58`) is separate and
unchanged — only the gaze zone detection uses these values.

**Hysteresis:** when gaze_y falls in the dead-band, the system inherits the previous
confirmed zone rather than switching to UNKNOWN. This prevents the gaze from flickering
at the boundary when the tracker wavers slightly at the zone edge.

### 4.8 Normalised Coordinates

Throughout the project, positions are stored as numbers between 0 and 1 instead of pixels.
This makes all calculations resolution-independent.

```
Normalised (0,0) = top-left corner of the screen
Normalised (1,1) = bottom-right corner of the screen
Normalised (0.5, 0.5) = exact centre of the screen

Converting to pixels:
  pixel_x = normalised_x × screen_width
  pixel_y = normalised_y × screen_height
```

---

## 5. File-by-File Breakdown

### `requirements.txt`

Lists the four Python packages that need to be installed.
`pip install -r requirements.txt` reads this file and installs everything.

```
mediapipe>=0.10.0    <- face landmark detection
opencv-python>=4.8.0 <- image processing and display
numpy>=1.24.0        <- numerical math
matplotlib>=3.7.0    <- charts for the debrief
```

### `setup.sh`

A shell script that automates the full setup:
1. Creates the virtual environment
2. Activates it
3. Upgrades pip
4. Installs requirements

Run it once: `bash setup.sh`

---

### `src/config.py`

**Purpose:** Single source of truth for every constant in the project.
No "magic numbers" should appear in any other file — they all come from here.

**How it is used:** Every other `src/*.py` file imports from this file:
```python
from src.config import PANEL_START_NORM, ZONE_OUTSIDE, BLINK_EAR_THRESHOLD
```

**What it contains:**

| Section | Constants | What they control |
|---------|-----------|-------------------|
| Display | `DISPLAY_WIDTH`, `DISPLAY_HEIGHT`, `WINDOW_TITLE` | The application window size |
| Camera | `DEFAULT_CAMERA_INDEX` | Which webcam to use |
| Cockpit Layout | `PANEL_START_NORM`, `GLARESHIELD_NORM`, `PILLAR_WIDTH_NORM` | Where the instrument panel starts on screen (normalised) |
| Derived pixels | `PANEL_START_PX`, `GLARESHIELD_PX`, `PILLAR_WIDTH_PX` | Same values but in pixels (computed once from the normalised values) |
| MediaPipe indices | `RIGHT_IRIS`, `LEFT_IRIS`, `RIGHT_EYE_OUTER`, etc. | Which of the 478 landmarks correspond to which facial features |
| Head pose | `HEAD_POSE_IDS`, `HEAD_POSE_3D` | The 6 landmarks used for head-pose estimation and their 3D coordinates on a generic face |
| Gaze estimation | `BLINK_EAR_THRESHOLD`, `MAX_HEAD_YAW_DEG`, `IRIS_WEIGHT`, `GAZE_SMOOTH_ALPHA` | Tuning knobs for the gaze algorithm |
| Zone thresholds | `ZONE_OUTSIDE`, `ZONE_INSIDE`, `ZONE_UNKNOWN`, `OUTSIDE_Y_MAX`, `INSIDE_Y_MIN` | Zone names and where each zone starts/ends on screen |
| Calibration | `CALIB_POINTS`, `CALIB_DWELL_SEC`, `CALIB_SETTLE_SEC`, `CALIB_FILE` | 9 screen positions shown during calibration and timing |
| Colours (BGR) | `SKY_HORIZON`, `PANEL_CLR`, `GAZE_DOT_CLR`, etc. | Every colour used when drawing the cockpit or HUD |

**Important:** All colours are in **BGR order** (Blue, Green, Red) because that is what
OpenCV expects. If you look up a colour in RGB (e.g. from a colour picker), swap the first
and last values.

---

### `src/eye_tracker.py`

**Purpose:** Wraps MediaPipe. Its only job is to take a camera image and return
face/eye data. It knows nothing about gaze direction or zones.

**Data structures it defines:**

```python
@dataclass
class IrisInfo:
    center_norm:   np.ndarray  # iris centre in normalised image coords (x,y)
    center_px:     np.ndarray  # iris centre in pixels
    outer_px:      np.ndarray  # outer eye corner in pixels
    inner_px:      np.ndarray  # inner eye corner in pixels
    eye_width:     float       # distance between corners in pixels
    offset_x:      float       # how far right iris is from eye centre (-0.5 to +0.5)
    offset_y:      float       # how far down iris is from eye centre
    iris_y_in_eye: float       # iris vertical position within the eye opening
                               # 0.0 = at top eyelid, 0.5 = centred, 1.0 = at bottom lid
                               # used for vertical gaze estimation (more reliable than offset_y)
```

```python
@dataclass
class EyeTrackingResult:
    face_detected:      bool         # was a face found in this frame?
    right_iris:         IrisInfo     # data for the right eye
    left_iris:          IrisInfo     # data for the left eye
    right_ear:          float        # Eye Aspect Ratio for right eye
    left_ear:           float        # Eye Aspect Ratio for left eye
    is_blinking:        bool         # True if both EARs are below threshold
    head_pose_pts_2d:   np.ndarray   # 6 landmark pixel positions for solvePnP
    all_landmarks_norm: np.ndarray   # all 478 landmarks (478×3 array)
    frame_shape:        tuple        # (height, width) of the camera frame
```

**`@dataclass` explained:** This Python decorator automatically generates `__init__`,
`__repr__`, and other boilerplate code. You just declare the fields and their types.

**The `_ensure_model()` function:**
Downloads `face_landmarker.task` from Google's servers if it doesn't exist yet.
Uses `urllib.request.urlretrieve` — a built-in Python function for downloading files.
The model is saved to `assets/face_landmarker.task`.

**The `EyeTracker` class:**

`__init__`: Creates the MediaPipe detector.
```python
options = tasks_vision.FaceLandmarkerOptions(
    base_options=tasks_python.BaseOptions(model_asset_path=model_path),
    num_faces=1,                                    # only track one face
    min_face_detection_confidence=MEDIAPIPE_MIN_CONF,  # 0.35 – lower threshold
    min_face_presence_confidence=MEDIAPIPE_MIN_CONF,   # allows detection further
    min_tracking_confidence=MEDIAPIPE_MIN_CONF,        # from the camera
)
self._landmarker = tasks_vision.FaceLandmarker.create_from_options(options)
```

`process(frame)`: The main method called every frame.
1. Convert BGR to RGB (MediaPipe needs RGB)
2. Wrap in `mp.Image`
3. Call `self._landmarker.detect(mp_image)`
4. Convert the 478 landmarks to a NumPy array
5. Call helper methods to extract iris info, EAR, head-pose points
6. Return `EyeTrackingResult`

`_iris_info(lm, iris_ids, outer_id, inner_id, top_lid_ids, bot_lid_ids, w, h)`: Static helper.
- Takes the full 478-landmark array
- Selects the 5 iris landmarks and averages them to get the iris centre
- Selects the two eye corner landmarks and computes `offset_x` / `offset_y`
- Selects the upper and lower eyelid landmarks and computes `iris_y_in_eye`:
  `iris_y_in_eye = (iris_center_y - top_lid_y) / (bot_lid_y - top_lid_y)`
  A minimum eye height of 0.012 (normalised) is enforced to prevent division blowing up when the eye is barely open or landmark detection is noisy.

`_ear(lm, ids, w, h)`: Static helper.
- Takes 6 landmark indices forming the eye outline
- Computes the Eye Aspect Ratio formula
- Returns a single float

`draw_debug_overlay(frame, result)`: Draws the face contour, eye outlines,
iris circles, and EAR value onto a copy of the camera frame (for the debug inset).

`release()`: Closes the MediaPipe detector and frees memory.

---

### `src/gaze_estimator.py`

**Purpose:** Takes the raw eye data from `EyeTracker` and converts it into a meaningful
screen gaze point. This is the "brain" of the gaze estimation.

**Data structure it defines:**

```python
@dataclass
class GazePoint:
    x:          float  # normalised screen x (0=left, 1=right)
    y:          float  # normalised screen y (0=top, 1=bottom)
    zone:       str    # "OUTSIDE", "INSIDE", or "UNKNOWN"
    confidence: float  # 0.0 to 1.0
    is_blink:   bool
    yaw_deg:    float  # head yaw in degrees (for debug display)
    pitch_deg:  float  # head pitch in degrees (for debug display)
```

**The `GazeEstimator` class:**

`__init__`: Sets up initial smoothed position at screen centre (0.5, 0.5),
initialises calibration coefficients to None, and tries to load a saved
calibration file from `logs/calibration.npz` automatically.

`estimate(result)` — the main method:
```
1. No face? → return last known position with UNKNOWN zone
2. Blinking? → return last gaze point with is_blink=True
3. Compute head pose (yaw, pitch) via _head_pose()
4. Get head-movement-invariant iris features via _raw_iris_position()
   returns (+offset_x, iris_y_in_eye) — NOT raw image coordinates
5. If calibrated → map through polynomial (_apply_calibration)
   else           → use heuristic formula (_heuristic)
6. Clamp result to [0,1]
7. Velocity clamp: limit single-frame delta to GAZE_MAX_JUMP
8. Deadzone: ignore movements smaller than GAZE_DEADZONE
9. Apply EMA smoothing
10. Classify zone (_classify) passing previous zone for hysteresis
11. Return GazePoint
```

`_head_pose(result)` — uses `cv2.solvePnP`:
- We know the 3D shape of a generic face (`HEAD_POSE_3D` from config)
- We see those same 6 points in the 2D camera image (`head_pose_pts_2d`)
- `solvePnP` finds the rotation that best explains the 2D observations
- `cv2.Rodrigues` converts the rotation vector to a rotation matrix
- We extract yaw and pitch as Euler angles using `math.atan2`

`_heuristic(yaw, pitch, right_iris, left_iris)` — no-calibration fallback:
```python
# Head yaw is the primary signal for left/right gaze
gaze_x = 0.5 + (yaw / MAX_HEAD_YAW_DEG) * 0.5

# iris_y_in_eye is the primary vertical signal (70%) – more reliable than head pitch
# Maps the typical range [0.25, 0.75] → [0.0, 1.0] on screen
iris_gaze_y = clip((mean_iris_y - 0.25) / 0.50, 0, 1)
pose_y      = 0.5 - (pitch / MAX_HEAD_PITCH_DEG) * 0.5
gaze_y      = 0.70 * iris_gaze_y + 0.30 * pose_y

# iris offset_x adds fine left/right correction
# Frame is pre-flipped (mirror), so +offset_x means iris is right = gaze right
gaze_x += mean(+iris.offset_x) * IRIS_WEIGHT
```

**Why `iris_y_in_eye` for vertical instead of head pitch or `offset_y`:**
Head pitch alone is unreliable for small vertical angles (looking slightly up at the
windshield vs. looking at instruments). `iris_y_in_eye` directly measures where the
iris sits between the eyelids, which is a much more sensitive and direct signal.

**Why `+offset_x` (not negated):**
The camera frame is flipped horizontally in `main.py` before any processing. In this
mirrored image, when you look right, the iris moves right, so `offset_x > 0`. Using
`+offset_x` therefore correctly pushes the gaze estimate to the right.

`_apply_calibration(iris_x, iris_y)` — with calibration:
```python
features = [1, iris_x, iris_y, iris_x*iris_y, iris_x², iris_y²]
screen_x = dot(coef_x, features)  # simple vector multiplication
screen_y = dot(coef_y, features)
```

`_confidence(result)`: Computes a quality score 0–1.
- Low EAR (eye partly closed) → lower confidence
- If one iris is missing → 60% of normal confidence

`_classify(x, y, confidence, last_zone)`: Returns zone name.
- confidence < 0.15 → UNKNOWN (tracking too poor to classify)
- y <= OUTSIDE_Y_MAX (0.57) → OUTSIDE
- y >= INSIDE_Y_MIN  (0.62) → INSIDE
- in the dead-band [0.57, 0.62] → **inherit `last_zone`** (hysteresis)
  This means the zone only changes when the eye movement is definitive,
  preventing the tracker from flickering to UNKNOWN at the boundary.

---

### `src/calibration.py`

**Purpose:** Runs the interactive calibration procedure and fits the polynomial model.

**The `Calibrator` class:**

`__init__`: Stores references to the eye tracker, gaze estimator, and the cockpit
background image (used as the backdrop during calibration).

`run(cap, window_name)` — the main calibration loop:
```
For each of the 9 calibration points:
  1. Show the dot on screen
  2. Flip the frame horizontally (must match main.py's flip for consistent features)
  3. Wait CALIB_SETTLE_SEC (0.7s) for the eyes to settle
     (the dot pulses with a ring animation during this time)
  4. Collect iris features for CALIB_DWELL_SEC (3.0s)
     Features collected: (+offset_x, iris_y_in_eye) — same as _raw_iris_position()
     (an arc fills around the dot showing progress)
  5. Outlier rejection: discard samples more than 1.5 std devs from the mean
  6. Take the median of remaining samples → one robust data point

After all points:
  If fewer than 4 points with 3+ clean samples → fail (not enough data to fit)
  Otherwise → fit polynomial, send to gaze_estimator, save to disk
```

**Why these features?** `(+offset_x, iris_y_in_eye)` are head-movement-invariant.
If the user shifts slightly in their chair between calibration and use, the absolute
iris coordinates change but `offset_x` (iris position relative to eye width) and
`iris_y_in_eye` (iris position relative to eyelid gap) stay the same.

**Why median and outlier rejection?** With a cheap webcam, some frames during
calibration will have landmark errors. Median is more robust than mean to these
outliers — a few bad frames cannot pull the calibration point significantly off.

`_render(idx, total, tx_px, ty_px, phase, elapsed)`:
Draws the calibration UI for one frame:
- Dark semi-transparent overlay on the cockpit background
- Instructions text at top
- The calibration dot (pulsing ring, then progress arc, then solid green)
- Crosshair lines through the dot

`_fit(iris_pts, screen_pts)`:
Builds the design matrix `X` where each row is `[1, ix, iy, ix*iy, ix², iy²]`,
then uses `numpy.linalg.lstsq` to find the best-fit coefficients.
`lstsq` means "least squares" — it finds the coefficients that minimise the
total squared error between the predicted and actual screen positions.

`_save(coef_x, coef_y)`:
Saves both coefficient arrays to `logs/calibration.npz` using `numpy.savez`.
The `.npz` format is a compressed archive of NumPy arrays.

---

### `src/cockpit_display.py`

**Purpose:** Draws the cockpit and composites all real-time overlays onto each frame.

**The `CockpitDisplay` class:**

`__init__`: Calls `_build_cockpit()` once and caches the result in `self._bg`.
The cockpit background never changes, so we only draw it once.

`get_background()`: Returns a copy of the pre-rendered background.
Used by `Calibrator` to draw calibration dots on top of the cockpit.

`render(gaze, debug, cam_frame, session_stats, paused)`:
Called every frame. Starts with a copy of the cached background and adds layers:
```
self._bg (copy)
  + _draw_zone_tint   (debug only: semi-transparent colour over current zone)
  + _draw_gaze_dot    (debug only: crosshair + ring at gaze position)
  + _draw_hud         (always: mode badge, timer, recording dot, zone label)
  + _draw_cam_inset   (debug only: small camera feed in bottom-right corner)
```

`_draw_zone_tint(frame, gaze)`:
Uses `cv2.addWeighted` to blend a coloured rectangle over the relevant zone.
`cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)` blends two images —
`alpha=0.18` means 18% overlay colour, 82% original cockpit.

`_draw_gaze_dot(frame, gaze)`:
Converts normalised gaze `(x, y)` to pixel coordinates:
```python
gx = int(gaze.x * DISPLAY_WIDTH)
gy = int(gaze.y * DISPLAY_HEIGHT)
```
Draws a crosshair and a circle whose radius reflects the confidence level.

`_draw_hud(frame, gaze, debug, stats, paused)`:
- **Mode badge** (top-left): "DEBUG" or "TEST" in a coloured box
- **Timer** (top-right): elapsed time in MM:SS format
- **Recording dot**: a blinking red dot in test mode (blinks using `int(time.time() * 2) % 2`)
- **Zone badge** (top-centre, debug only): "OUTSIDE COCKPIT" or "INSIDE COCKPIT"
- **Stats line** (bottom, debug only): FPS, confidence, yaw, calibration status
- **PAUSED banner**: full-screen dimmed overlay with large PAUSED text

`_draw_cam_inset(frame, cam_frame)`:
Resizes the camera frame to 240×180 and pastes it in the bottom-right corner.

`_build_cockpit()` — **the cockpit renderer**:
Generates the cockpit background procedurally using OpenCV drawing functions.
It is modelled loosely on an Airbus A320 cockpit.

Structure (top to bottom):
```
1. Sky gradient         – cv2.line() per row, interpolating SKY_TOP -> SKY_HORIZON colour
2. Ground strip         – dark green below the horizon line
3. Windshield frame     – black border around the sky area
4. Centre divider       – vertical bar between left and right windshield panels
5. Left/right pillars   – dark vertical bars on the sides
6. Glareshield          – near-black horizontal bar with FCU knobs
7. Instrument panel     – dark charcoal background with subtle stripe texture
8. PFD display          – attitude indicator with sky/ground halves and aircraft symbol
9. ND display           – navigation display with compass rose and heading arrow
10. ENG display         – two N1 gauge arcs with percentages
11. SYS display         – simplified ECAM system page
12. MCDU panel          – key grid representing the flight management computer
13. Throttle levers     – orange-topped rectangles
14. Centre pedestal     – vertical dark panel between the two displays
```

Helper functions:
- `_draw_display(img, x1, y1, x2, y2, label)`: Draws a generic screen bezel (grey frame + black face)
- `_draw_n1_gauges(...)`: Draws two arc-style engine N1 gauges using `cv2.ellipse`
- `_draw_sys_page(...)`: Draws simple text items for the system page
- `_draw_mcdu_keys(...)`: Draws a grid of small key rectangles

---

### `src/session_manager.py`

**Purpose:** Records every gaze event during the flight, tracks statistics in real time,
and saves everything to a JSON file at the end.

**Data structures it defines:**

```python
@dataclass
class GazeEvent:
    timestamp:  float  # seconds since session start
    zone:       str    # "OUTSIDE", "INSIDE", or "UNKNOWN"
    gaze_x:     float  # normalised screen x
    gaze_y:     float  # normalised screen y
    confidence: float
    is_blink:   bool
```

```python
@dataclass
class SessionStats:
    elapsed_sec:              float  # total session duration so far
    fps:                      float  # current frames per second
    calibrated:               bool   # is calibration active?
    outside_sec:              float  # total seconds looking outside
    inside_sec:               float  # total seconds looking inside
    unknown_sec:              float  # total seconds with unknown gaze
    outside_pct:              float  # outside as % of tracked time
    inside_pct:               float  # inside as % of tracked time
    transitions:              int    # how many times zone changed
    blink_count:              int    # total blinks detected
    max_outside_fixation_sec: float  # longest continuous outside gaze
    max_inside_fixation_sec:  float  # longest continuous inside gaze
    current_zone:             str    # what zone the gaze is in right now
    current_streak:           float  # how long in current zone so far
```

**The `SessionManager` class:**

`__init__`: Records the session start time, initialises duration counters for each zone,
and sets up a list to hold every `GazeEvent`.

`update(gaze)` — called every frame:
1. Appends the current timestamp to `_fps_window`, then calculates FPS
   as `(number of timestamps in last 2 seconds) / 2`
2. If `gaze is None` → face lost, close current zone streak
3. If `gaze.is_blink` → increment blink count, return
4. Otherwise → append a `GazeEvent` to `self._events`
5. If the zone changed → call `_close_zone_streak()`

`_close_zone_streak(now, new_zone)`:
Calculates how long we were in the previous zone, adds it to the total,
updates the maximum fixation record for that zone, and counts a transition
if we switched between OUTSIDE and INSIDE (not just to/from UNKNOWN).

`get_stats(calibrated)`:
Computes a `SessionStats` snapshot. It also adds the *current in-progress streak*
(the time since the last zone change) to the appropriate zone total, so the stats
are always up to date even mid-streak.

`save()`:
Builds a Python dictionary, converts it to JSON, and writes to
`logs/session_<timestamp>.json`.
`json.dump(payload, fh, indent=2)` writes human-readable indented JSON.
`asdict(e)` converts a dataclass to a dictionary automatically.

`_timestamp_str()`: Returns a string like `"20240101_120000"` using `datetime.now().strftime`.

---

### `src/debrief.py`

**Purpose:** Loads session data and draws a four-panel analysis window using Matplotlib.

**Public functions:**

`show_debrief(session_path)`: Loads a JSON file and calls `_render()`.

`show_debrief_from_stats(stats_dict, session_id, events)`:
Called from `main.py` at session end, using the in-memory data without needing to reload
the JSON file.

**`_render(data)`:**
Creates a Matplotlib figure with a `GridSpec` layout — a grid that lets you place
different charts in different positions.

```
GridSpec(3 rows, 3 columns):
Row 0-1, Col 0:   Pie chart
Row 0,   Col 1-2: Timeline
Row 1,   Col 1-2: Heatmap
Row 2,   Col 0-2: Stats table
```

**`_draw_pie(ax, st)`:**
Uses `ax.pie()` to draw a proportional circle chart split between outside, inside,
and unknown time. Each wedge is labelled with a percentage.

**`_draw_timeline(ax, evs, duration)`:**
Converts the list of gaze events into a horizontal bar chart where each bar segment
is coloured based on the zone at that timestamp.
Uses `ax.barh()` (horizontal bar chart) with very short bars stacked horizontally.

**`_draw_heatmap(ax, evs)`:**
Builds a 2D histogram of gaze positions (`numpy.histogram2d`) and displays it as an image
(`ax.imshow`) using the `inferno` colour map (black → red → yellow → white).
Denser areas appear brighter. A cyan dashed line marks the boundary between zones.

**`_draw_stats_table(ax, st, duration)`:**
Turns the axes into a plain-text table by disabling the axis with `ax.axis("off")`
and placing text at absolute positions using `ax.text(..., transform=ax.transAxes)`.

---

### `src/main.py`

**Purpose:** Entry point. Parses command-line arguments, initialises all components,
runs the main loop, and tears everything down cleanly at the end.

**`parse_args()`:**
Uses Python's built-in `argparse` module to define all command-line flags.
`action="store_true"` means the flag is a boolean — present = True, absent = False.

**`open_camera(index)`:**
Tries to open the webcam with DirectShow first (`cv2.CAP_DSHOW`) — a Windows-specific
API that tends to be faster. Falls back to the default backend if DirectShow is not available.
Sets resolution to 640×480 and target FPS to 30.

**`main()`:**
1. Parse arguments (`--mode`, `--camera`, `--calibrate`, `--no-calib`, `--session`, `--windowed`)
2. Open camera (640×480 @ 30fps via DirectShow on Windows)
3. Create `EyeTracker` (downloads model if needed)
4. Create `GazeEstimator` (loads calibration if file exists)
5. Create `CockpitDisplay` (builds cockpit background)
6. Create `SessionManager`
7. Create OpenCV window — **fullscreen by default**; pass `--windowed` for a resizable window
8. Run optional startup calibration (restores fullscreen afterwards)
9. Enter the **main loop** (see below)
10. On exit: release camera, close tracker, save session, show debrief

**Fullscreen behaviour:** The window opens fullscreen by default using
`cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)`.
After calibration (both startup `--calibrate` and mid-session `C` key), fullscreen is
explicitly re-applied because calibration renders its own frames and can reset window state.

**The main loop** (runs ~30 times/second):
```python
while True:
    ret, cam_frame = cap.read()          # get one frame from webcam
    cam_frame = cv2.flip(cam_frame, 1)   # mirror it horizontally

    if not paused:
        eye_data = eye_tracker.process(cam_frame)   # MediaPipe
        gaze     = gaze_estimator.estimate(eye_data) # gaze point
        session.update(gaze)                         # record it

    stats = session.get_stats(...)

    frame = cockpit.render(gaze=gaze, ...)  # build display frame
    cv2.imshow(WINDOW_TITLE, frame)          # show it

    key = cv2.waitKey(1) & 0xFF              # check for key press
    if key == ord("q") or key == 27: break  # Q or ESC = quit
    elif key == ord("p"): paused = not paused
    elif key == ord("d"): show_debug = not show_debug
    elif key == ord("c"): run calibration
    elif key == ord("r"): reset calibration
    elif key == ord("s"): save screenshot
```

`cv2.waitKey(1)` waits 1 millisecond for a key press and returns the key code.
`& 0xFF` masks to the lowest 8 bits (handles some platform differences).

**Why `cv2.flip(cam_frame, 1)`?**
Without flipping, when the person moves their head to their right, the face appears
to move LEFT in the camera image (the camera sees the mirror image of the scene).
This would make gaze estimation backwards. Flipping makes the image behave like a mirror,
matching intuition.

---

## 6. Data Flow Through the Pipeline

Here is how the data transforms at each step for one example frame:

```
Camera outputs: BGR image (640×480 pixels)

EyeTracker.process():
  Input:  BGR array shape (480, 640, 3)
  Step 1: Convert BGR -> RGB
  Step 2: mp.Image(SRGB, data=rgb)
  Step 3: landmarker.detect(mp_image)
  Step 4: lm = np.array([[p.x, p.y, p.z] ...])  # shape (478, 3), values 0-1
  Step 5: Extract iris centres, offsets, EAR, head-pose points
  Output: EyeTrackingResult(
    face_detected=True,
    right_iris=IrisInfo(center_norm=[0.38, 0.44], offset_x=-0.12, ...),
    left_iris=IrisInfo(center_norm=[0.61, 0.44], offset_x=+0.08, ...),
    right_ear=0.27, left_ear=0.26, is_blinking=False,
    head_pose_pts_2d=[[320,240],[315,310],...],  # 6 points in pixels
    all_landmarks_norm=<(478,3) array>
  )

GazeEstimator.estimate():
  Input: EyeTrackingResult (above)
  Step 1: solvePnP -> yaw=+5.2°, pitch=-3.1°
  Step 2: raw iris position -> mean of both eyes: (0.495, 0.44)
  Step 3: If calibrated: polynomial -> gaze=(0.52, 0.31)
          If not:        heuristic  -> gaze=(0.54, 0.28)
  Step 4: Clamp to [0,1]
  Step 5: velocity clamp |dy|=0.02 < GAZE_MAX_JUMP(0.09) -> pass through
          deadzone     |dy|=0.02 >= GAZE_DEADZONE(0.022) -> update
  Step 6: EMA smooth:
          smooth_x = 0.82×0.50 + 0.18×0.54 = 0.507
          smooth_y = 0.82×0.30 + 0.18×0.28 = 0.295
  Step 7: confidence = min(1, 0.265/0.3) × 1.0 = 0.88
  Step 8: y=0.295 < OUTSIDE_Y_MAX(0.57) -> zone = "OUTSIDE"
  Output: GazePoint(x=0.514, y=0.293, zone="OUTSIDE", confidence=0.88)

SessionManager.update():
  - Appends GazeEvent(timestamp=12.34, zone="OUTSIDE", gaze_x=0.514, ...)
  - prev_zone was "OUTSIDE" -> no transition, streak continues

CockpitDisplay.render():
  - Copy of pre-rendered cockpit background
  - Draw sky tint (zone=OUTSIDE, debug=True)
  - Draw gaze dot at pixel (int(0.514×1280), int(0.293×720)) = (658, 211)
  - Draw HUD: "DEBUG" badge, timer "00:12", zone label "OUTSIDE COCKPIT"
  - Paste camera inset at bottom-right

cv2.imshow() -> displayed on screen
```

---

## 7. Key Algorithms Step-by-Step

### 7.1 EAR (Eye Aspect Ratio)

```
Six landmarks around the eye:
P1 = outer corner
P2 = upper-outer lid
P3 = upper-inner lid
P4 = inner corner
P5 = lower-inner lid
P6 = lower-outer lid

Distances:
  A = ||P2 - P6||  (vertical: upper-outer to lower-outer)
  B = ||P3 - P5||  (vertical: upper-inner to lower-inner)
  C = ||P1 - P4||  (horizontal: outer to inner corner)

EAR = (A + B) / (2 × C)

Open eye:  A≈15px, B≈14px, C≈50px  ->  EAR = 29 / 100 = 0.29
Blinking:  A≈2px,  B≈2px,  C≈50px  ->  EAR = 4  / 100 = 0.04
```

Code in `eye_tracker.py`:
```python
pts = lm[ids][:, :2] * np.array([w, h])   # convert normalised -> pixels
a   = np.linalg.norm(pts[1] - pts[5])     # ||P2 - P6||
b   = np.linalg.norm(pts[2] - pts[4])     # ||P3 - P5||
c   = np.linalg.norm(pts[0] - pts[3])     # ||P1 - P4||
return (a + b) / (2.0 * c)
```

### 7.2 Head Pose via solvePnP

```
Inputs:
  object_points: 3D positions of 6 face landmarks in mm (from a generic head model)
  image_points:  2D pixel positions of those same landmarks in the camera image
  camera_matrix: approximation of the camera's focal length and principal point

Process:
  cv2.solvePnP() finds rotation vector (rvec) and translation vector (tvec)
  such that projecting object_points with that rotation gives image_points.

  cv2.Rodrigues(rvec) converts rotation vector -> 3×3 rotation matrix R

Extract Euler angles from R (ZYX convention):
  sy    = sqrt(R[0,0]² + R[1,0]²)
  yaw   = atan2(R[1,0],  R[0,0])   # left/right head rotation
  pitch = atan2(-R[2,0], sy)        # up/down head tilt
```

### 7.3 Calibration Polynomial Fit

```
We have N pairs: (iris_x_i, iris_y_i) -> (screen_x_i, screen_y_i)

Build design matrix X (N rows × 6 columns):
  X[i] = [1,  iris_x,  iris_y,  iris_x×iris_y,  iris_x²,  iris_y²]

Solve for coefficients using least squares:
  coef_x = argmin ||X × coef_x - screen_x_values||²
  coef_y = argmin ||X × coef_y - screen_y_values||²

numpy.linalg.lstsq(X, screen_x_values) computes this directly.

Prediction for new iris position:
  features = [1, iris_x, iris_y, iris_x×iris_y, iris_x², iris_y²]
  screen_x = dot(coef_x, features)
  screen_y = dot(coef_y, features)
```

### 7.4 Exponential Moving Average

```
Each frame:
  raw = new gaze estimate
  smooth = alpha × smooth_prev + (1 - alpha) × raw

With alpha=0.65:
Frame 1: smooth = 0.65×0.5 + 0.35×0.7 = 0.570
Frame 2: smooth = 0.65×0.570 + 0.35×0.4 = 0.511
Frame 3: smooth = 0.65×0.511 + 0.35×0.6 = 0.542
...converges toward stable values, not jumping with every noisy frame
```

---

## 8. How to Make Common Changes

### Change the zone boundary (where instrument panel starts)

In `src/config.py`, change:
```python
PANEL_START_NORM = 0.58   # instrument panel starts at 58% down the screen
```
This single value controls the zone thresholds (`OUTSIDE_Y_MAX`, `INSIDE_Y_MIN`)
and the cockpit layout drawing (`PANEL_START_PX`) simultaneously.

### Change the display resolution

In `src/config.py`:
```python
DISPLAY_WIDTH  = 1920   # was 1280
DISPLAY_HEIGHT = 1080   # was 720
```
All other calculations derive from these, so nothing else needs to change.

### Add a third zone (e.g. "LEFT PANEL")

1. In `config.py`: add `ZONE_LEFT_PANEL = "LEFT_PANEL"` and define x/y bounds
2. In `gaze_estimator.py`: add an extra condition in `_classify()`
3. In `session_manager.py`: add `ZONE_LEFT_PANEL: 0.0` to `_zone_durations`
4. In `cockpit_display.py`: add a tint colour and handle it in `_draw_zone_tint()`
5. In `debrief.py`: add the new zone to the pie chart, timeline, and stats table

### Use a different camera

Pass `--camera 1` (or 2, etc.) on the command line.
Or change `DEFAULT_CAMERA_INDEX = 0` in `config.py`.

### Make calibration faster or slower

In `config.py`:
```python
CALIB_DWELL_SEC  = 3.0   # reduce to 1.5 for faster calibration (less robust)
CALIB_SETTLE_SEC = 0.7   # time to look before collecting starts
```

### Adjust gaze smoothing

In `config.py`:
```python
GAZE_SMOOTH_ALPHA = 0.82   # EMA alpha
# Range 0.0–1.0
# 0.0 = no smoothing, follows every raw measurement
# 1.0 = never moves, always shows initial value
# 0.65 = fast and responsive (good camera)
# 0.82 = smooth (current – tuned for cheap webcams)

GAZE_DEADZONE = 0.022      # movements below this are ignored (suppresses micro-jitter)
GAZE_MAX_JUMP = 0.09       # single-frame delta clamped to this (rejects noise spikes)
```

### Change how blink detection works

In `config.py`:
```python
BLINK_EAR_THRESHOLD = 0.18
# Increase to 0.22 if blinks are not being detected
# Decrease to 0.15 if false positives (non-blinks treated as blinks)
```

### Add a new statistic to the debrief

1. Compute it in `session_manager.py` and add it to `SessionStats`
2. Include it in the dictionary returned by `save()` and `get_stats()`
3. Add a row for it in `_draw_stats_table()` in `debrief.py`

---

## 9. Glossary

| Term | Meaning |
|------|---------|
| **BGR** | Blue-Green-Red — OpenCV's colour channel order (opposite of the common RGB order) |
| **Calibration** | The process of recording known gaze positions to fit a personalised gaze model |
| **Dataclass** | A Python class created with `@dataclass` that automatically generates `__init__` and other boilerplate |
| **EAR** | Eye Aspect Ratio — a number that measures how open an eye is; drops near zero during blinks |
| **EMA** | Exponential Moving Average — a smoothing technique that weights recent values more than old ones |
| **Fixation** | A period where gaze stays in the same zone continuously |
| **FPS** | Frames Per Second — how many camera images are processed each second |
| **Head Pose** | The rotation of the head in 3D space: yaw (left/right), pitch (up/down), roll (tilt) |
| **Iris** | The coloured ring of the eye; its position within the eye socket indicates gaze direction |
| **Landmark** | A numbered point on the face detected by MediaPipe; there are 478 of them |
| **Least Squares** | A mathematical method for fitting a function to data by minimising total squared error |
| **Normalised coordinate** | A value between 0 and 1, representing a position relative to the image/screen size |
| **NumPy array** | An efficient multi-dimensional array for numerical data; shape `(478, 3)` means 478 rows, 3 columns |
| **Polynomial** | A mathematical function like `a + b*x + c*x²` — used here to map iris position to screen gaze |
| **solvePnP** | OpenCV function that solves the "Perspective-n-Point" problem to find 3D head rotation from 2D landmark positions |
| **Tasks API** | MediaPipe's modern API (0.10+); replaces the deprecated `mp.solutions` API |
| **Transition** | A change from one zone to another (e.g. OUTSIDE -> INSIDE) |
| **venv** | Python virtual environment — an isolated Python installation for one project |
| **Zone** | A labelled region of the screen: OUTSIDE (windshield), INSIDE (instrument panel), UNKNOWN |
