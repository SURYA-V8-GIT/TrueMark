"""
Centralized configuration and dynamic filesystem paths for VisionAttend.

All paths are resolved relative to the project root using pathlib so the
application runs reliably regardless of the caller's working directory.
"""

import os
from pathlib import Path

# Suppress verbose TensorFlow C++ INFO/WARNING logs during CLI & server startup.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

APP_NAME = "VisionAttend"
APP_TAGLINE = "Real-time facial recognition attendance management system"
APP_AUTHOR = "Surya"

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
TEMPLATES_DIR = SRC_DIR / "templates"

DATA_DIR = ROOT_DIR / "data"
FACES_DIR = DATA_DIR / "faces"
ATTENDANCE_DIR = DATA_DIR / "attendance"
DB_PATH = DATA_DIR / "visionattend.db"
DEFAULT_EXPORT_CSV = ATTENDANCE_DIR / "visionattend_attendance.csv"

MODELS_DIR = ROOT_DIR / "models"
DETECTOR_MODEL_PATH = MODELS_DIR / "blaze_face_short_range.tflite"
LANDMARKER_MODEL_PATH = MODELS_DIR / "face_landmarker.task"

# Recognition & attendance tuning
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5000
DEDUPE_MINUTES = 5
MARGIN_RATIO = 0.15
RECOGNITION_HISTORY_LEN = 6
RECOGNITION_CONFIRM_COUNT = 4
MAX_FACES_PER_FRAME = 5

# Liveness / Anti-Spoofing (EAR blink + micro-movement variance)
LEFT_EYE_LANDMARKS = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_LANDMARKS = (362, 385, 387, 263, 373, 380)
EAR_BLINK_LOW = 0.21
EAR_BLINK_HIGH = 0.25
EAR_BLINK_MIN_FRAMES = 1
EAR_BLINK_MAX_FRAMES = 4
LIVENESS_POSE_WINDOW = 8
LIVENESS_MIN_POSE_STD = 0.15
LIVENESS_MIN_EAR_STD = 0.004
LIVENESS_VERIFICATION_TTL_SECONDS = 12.0

# Enrollment quality gate thresholds (OpenCV)
QUALITY_MIN_SHARPNESS = 60.0
QUALITY_MIN_BRIGHTNESS = 45.0
QUALITY_MAX_BRIGHTNESS = 225.0
QUALITY_MIN_FACE_RATIO = 0.12
QUALITY_MIN_FACE_PX = 64

# Default persisted application settings
DEFAULT_SETTINGS = {
    "work_start_time": "09:30",
    "late_grace_minutes": 15,
    "checkout_cooldown_seconds": 60,
    "recognition_threshold": 0.68,
    "liveness_required": True,
}

# OpenCV CLI capture settings
CAPTURE_WIDTH = 640
CAPTURE_HEIGHT = 480
RECOGNITION_EVERY_N_FRAMES = 3
HOLD_FRAMES_REQUIRED = 8

CSV_HEADERS = [
    "Person Name",
    "Member Code",
    "Department",
    "Date",
    "Check-In Time",
    "Check-Out Time",
    "Duration (min)",
    "Status",
    "Confidence (%)",
    "Method",
    "Liveness Verified",
    "Timestamp",
]


def ensure_directories() -> None:
    """Create required runtime directories if they do not exist."""
    for directory in (DATA_DIR, FACES_DIR, ATTENDANCE_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
