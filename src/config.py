"""
config.py – All tunable constants and layout definitions.
Edit this file to adjust display size, camera index, zone boundaries, etc.
"""

import numpy as np

# ─── Display ──────────────────────────────────────────────────────────────────
WINDOW_TITLE    = "Pilot Gaze Tracker"
DISPLAY_WIDTH   = 1280
DISPLAY_HEIGHT  = 720

# ─── Camera ───────────────────────────────────────────────────────────────────
DEFAULT_CAMERA_INDEX = 0          # Change if your webcam is not device 0

# ─── Cockpit Layout (normalised, y=0 top, y=1 bottom) ─────────────────────────
PANEL_START_NORM       = 0.58     # Instrument panel starts at 58 % down
GLARESHIELD_NORM       = 0.04     # Thin dark bar above panel
PILLAR_WIDTH_NORM      = 0.06     # Left / right pillar width

# Derived pixel values (computed once)
PANEL_START_PX    = int(DISPLAY_HEIGHT * PANEL_START_NORM)
GLARESHIELD_PX    = int(DISPLAY_HEIGHT * GLARESHIELD_NORM)
PILLAR_WIDTH_PX   = int(DISPLAY_WIDTH  * PILLAR_WIDTH_NORM)

# ─── MediaPipe Landmark Indices ────────────────────────────────────────────────
# Iris (requires refine_landmarks=True – adds indices 468-477)
RIGHT_IRIS   = [468, 469, 470, 471, 472]   # [centre, right, bottom, left, top]
LEFT_IRIS    = [473, 474, 475, 476, 477]

# Eye corners
RIGHT_EYE_OUTER = 33
RIGHT_EYE_INNER = 133
LEFT_EYE_INNER  = 362
LEFT_EYE_OUTER  = 263

# EAR landmarks [outer, top-outer, top-inner, inner, bot-inner, bot-outer]
RIGHT_EAR_PTS = [33,  160, 158, 133, 153, 144]
LEFT_EAR_PTS  = [263, 387, 385, 362, 373, 380]

# Eyelid landmarks for iris-in-eye vertical position computation
RIGHT_EYE_TOP_LID = [160, 158]   # upper eyelid (right eye)
RIGHT_EYE_BOT_LID = [153, 144]   # lower eyelid (right eye)
LEFT_EYE_TOP_LID  = [387, 385]   # upper eyelid (left eye)
LEFT_EYE_BOT_LID  = [373, 380]   # lower eyelid (left eye)

# Head-pose estimation – 6 stable landmarks
HEAD_POSE_IDS = [1, 152, 33, 263, 61, 291]
HEAD_POSE_3D  = np.array([
    [  0.0,    0.0,    0.0],   # 1   Nose tip
    [  0.0,  -63.6,  -12.5],   # 152 Chin
    [-43.3,   32.7,  -26.0],   # 33  Right eye outer corner
    [ 43.3,   32.7,  -26.0],   # 263 Left  eye outer corner
    [-28.9,  -28.9,  -24.1],   # 61  Right mouth corner
    [ 28.9,  -28.9,  -24.1],   # 291 Left  mouth corner
], dtype=np.float64)

# ─── Gaze Estimation ──────────────────────────────────────────────────────────
BLINK_EAR_THRESHOLD = 0.18   # EAR < threshold -> blink, skip recording
MAX_HEAD_YAW_DEG    = 40.0   # ±40° yaw maps to screen x 0..1
MAX_HEAD_PITCH_DEG  = 30.0   # ±30° pitch maps to screen y 0..1
IRIS_WEIGHT         = 0.35   # Iris fine-correction contribution (heuristic x-axis)
GAZE_SMOOTH_ALPHA   = 0.82   # EMA alpha (higher = more smoothing / lag)
GAZE_DEADZONE       = 0.022  # Minimum movement before smoothed position updates
GAZE_MAX_JUMP       = 0.09   # Maximum single-frame delta (noise spike rejection)
MEDIAPIPE_MIN_CONF  = 0.35   # MediaPipe detection/tracking confidence threshold

# ─── Zone Classification ───────────────────────────────────────────────────────
ZONE_OUTSIDE = "OUTSIDE"
ZONE_INSIDE  = "INSIDE"
ZONE_UNKNOWN = "UNKNOWN"

# Normalised gaze-y thresholds for zone classification.
# Deliberately wider than the physical glareshield gap: webcam iris tracking
# has limited vertical range, so the threshold must account for that.
# (The cockpit visual layout is controlled by PANEL_START_NORM above, not here.)
OUTSIDE_Y_MAX = 0.57   # gaze_y < this  -> OUTSIDE  (was tied to 0.54)
INSIDE_Y_MIN  = 0.62   # gaze_y > this  -> INSIDE   (was tied to 0.58)

# ─── Calibration ──────────────────────────────────────────────────────────────
CALIB_POINTS = [
    (0.50, 0.50),   # Centre – right at zone boundary, most critical point
    (0.50, 0.10),   # Top-centre    (windshield)
    (0.50, 0.82),   # Bottom-centre (instrument panel)
    (0.10, 0.10),   # Top-left
    (0.90, 0.10),   # Top-right
    (0.10, 0.82),   # Bottom-left
    (0.90, 0.82),   # Bottom-right
    (0.10, 0.50),   # Middle-left   (zone boundary)
    (0.90, 0.50),   # Middle-right  (zone boundary)
]
CALIB_DWELL_SEC  = 3.0    # Collect data for this long per point
CALIB_SETTLE_SEC = 0.7    # Ignore frames right after dot appears
CALIB_DOT_RADIUS = 18
CALIB_FILE       = "logs/calibration.npz"

# ─── Session ──────────────────────────────────────────────────────────────────
LOGS_DIR          = "logs"
SESSION_RECORD_HZ = 30    # Gaze events per second stored to log

# ─── Colors (BGR for OpenCV) ───────────────────────────────────────────────────
SKY_HORIZON   = (250, 230, 210)   # BGR: light horizon blue
SKY_TOP       = (235, 185, 115)   # BGR: clear sky blue at top
PANEL_CLR     = (28,  28,  28 )
GLARESHIELD   = (14,  14,  14 )
PILLAR_CLR    = (38,  40,  45 )
BEZEL_CLR     = (55,  55,  60 )
GAUGE_FACE    = (10,  12,  18 )
STRIPE_CLR    = (48,  48,  48 )

# UI
GAZE_DOT_CLR  = (0,   255,  60)
GAZE_LOST_CLR = (0,   80,  220)
TEXT_CLR      = (230, 230, 230)
WARN_CLR      = (30,  100, 255)
SUCCESS_CLR   = (60,  220,  60)
ACCENT_CLR    = (0,   180, 255)
WHITE         = (255, 255, 255)
BLACK         = (0,   0,     0)
RED           = (0,   0,   220)
AMBER         = (0,   165, 255)
GREEN_CLR     = (0,   200,  80)
OUTSIDE_TINT  = (50,  170, 255)   # zone debug tint
INSIDE_TINT   = (50,  230, 120)
