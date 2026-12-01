"""
Centralized configuration and dynamic filesystem paths for TrueMark.

All paths are resolved relative to the project root using pathlib so the
application runs reliably regardless of the caller's working directory.
"""

import os
from pathlib import Path

# Suppress verbose TensorFlow C++ INFO/WARNING logs during CLI & server startup.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

APP_NAME = "TrueMark"
APP_TAGLINE = "Real-time facial recognition attendance management system"
APP_AUTHOR = "Surya"

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
TEMPLATES_DIR = SRC_DIR / "templates"
STATIC_DIR = SRC_DIR / "static"

DATA_DIR = ROOT_DIR / "data"
FACES_DIR = DATA_DIR / "faces"
ATTENDANCE_DIR = DATA_DIR / "attendance"
_LEGACY_APP_SLUG = "vision" + "attend"
LEGACY_DB_PATH = DATA_DIR / f"{_LEGACY_APP_SLUG}.db"
DB_PATH = DATA_DIR / "truemark.db"
LEGACY_EXPORT_CSV = ATTENDANCE_DIR / f"{_LEGACY_APP_SLUG}_attendance.csv"
DEFAULT_EXPORT_CSV = ATTENDANCE_DIR / "truemark_attendance.csv"

MODELS_DIR = ROOT_DIR / "models"
DETECTOR_MODEL_PATH = MODELS_DIR / "blaze_face_short_range.tflite"
LANDMARKER_MODEL_PATH = MODELS_DIR / "face_landmarker.task"

# Valid student branches
VALID_BRANCHES = ("CSD", "CSM", "CSE", "MECH", "ECE")

# Recognition & attendance tuning
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5000
DEDUPE_MINUTES = 5
MARGIN_RATIO = 0.15
MIN_RUNNER_UP_MARGIN = 0.09
RECOGNITION_HISTORY_LEN = 4
RECOGNITION_CONFIRM_COUNT = 3
FAST_TRACK_MAX_DISTANCE = 0.42
FAST_TRACK_MIN_MARGIN = 0.12
VERIFIED_REEMBED_COOLDOWN_SECONDS = 2.5
MAX_FACES_PER_FRAME = 5
ALIGNED_FACE_SIZE = 112

# Detection, quality gate & preprocessing tuning
DETECTION_MAX_WIDTH = 480
MIN_FACE_WIDTH_PX = 40
RECOGNITION_MIN_FACE_PX = 72
RECOGNITION_MIN_BLUR_VARIANCE = 40.0
RECOGNITION_MIN_BRIGHTNESS = 26.0
RECOGNITION_MAX_BRIGHTNESS = 240.0
RECOGNITION_MIN_CONTRAST = 12.0
RECOGNITION_MAX_YAW_DEG = 25.0
RECOGNITION_MAX_PITCH_DEG = 20.0
RECOGNITION_MAX_ROLL_DEG = 25.0
CLAHE_DARK_THRESHOLD = 65.0
CLAHE_BRIGHT_THRESHOLD = 210.0
QUALITY_WARN_BLUR_VARIANCE = 25.0

# Bounded tracker memory limits for continuous multi-hour runs
TRACK_TIMEOUT_SECONDS = 4.0
SESSION_TRACK_TTL_SECONDS = 300.0
MAX_TRACKS_PER_SESSION = 32
MAX_TRACKED_SESSIONS = 64
SPOOF_MAX_TRACKS = 64

# Liveness / Anti-Spoofing (EAR blink + head-turn + micro-movement variance)
LEFT_EYE_LANDMARKS = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_LANDMARKS = (362, 385, 387, 263, 373, 380)
EAR_BLINK_LOW = 0.225
EAR_BLINK_HIGH = 0.245
EAR_BLINK_MIN_FRAMES = 1
EAR_BLINK_MAX_FRAMES = 4
LIVENESS_POSE_WINDOW = 8
LIVENESS_MIN_POSE_STD = 0.15
LIVENESS_MIN_EAR_STD = 0.004
LIVENESS_VERIFICATION_TTL_SECONDS = 12.0
HEAD_TURN_CHALLENGE_MIN_DEG = 10.0

# Mobile Screen & Photo Presentation Attack Detection (Passive Shield)
VALID_SPOOF_SENSITIVITIES = ("relaxed", "balanced", "strict")
SPOOF_SENSITIVITY_PRESETS = {
    "strict": {"block": 0.46, "borderline": 0.32},
    "balanced": {"block": 0.56, "borderline": 0.40},
    "relaxed": {"block": 0.66, "borderline": 0.48},
}
SPOOF_SIGNAL_WEIGHTS = {
    "bezel": 0.34,
    "moire": 0.24,
    "color_glare": 0.22,
    "flatness": 0.20,
}
SPOOF_ROLLING_WINDOW = 3
SPOOF_LOG_COOLDOWN_SECONDS = 10.0

# Default persisted application settings
DEFAULT_SETTINGS = {
    "work_start_time": "09:30",
    "late_grace_minutes": 0,
    "checkout_cooldown_seconds": 60,
    "checkout_enabled": False,
    "recognition_threshold": 0.58,
    "liveness_required": True,
    "spoof_shield_enabled": True,
    "spoof_sensitivity": "balanced",
}

# OpenCV CLI capture settings
CAPTURE_WIDTH = 640
CAPTURE_HEIGHT = 480
RECOGNITION_EVERY_N_FRAMES = 3
HOLD_FRAMES_REQUIRED = 8

CSV_HEADERS = [
    "Roll No",
    "Name",
    "Branch",
    "Date",
    "Time",
    "Status",
    "Original Status",
    "Reason",
    "Method",
]


def ensure_directories() -> None:
    """Create required runtime directories if they do not exist."""
    for directory in (DATA_DIR, FACES_DIR, ATTENDANCE_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
