"""
Face embedding generation and similarity scoring for VisionAttend.

Uses DeepFace with `detector_backend="skip"` because face cropping is already
performed by MediaPipe in `face_detector.py`.
"""

import numpy as np
from deepface import DeepFace

MODEL_NAME = "ArcFace"

DEFAULT_THRESHOLDS = {
    "Facenet": 0.40,
    "Facenet512": 0.30,
    "ArcFace": 0.68,
    "VGG-Face": 0.40,
}


def get_embedding(face_crop_bgr: np.ndarray) -> np.ndarray:
    """
    Compute a 1D float32 face embedding vector from a pre-cropped BGR face image.
    """
    result = DeepFace.represent(
        img_path=face_crop_bgr,
        model_name=MODEL_NAME,
        detector_backend="skip",
        enforce_detection=False,
    )
    return np.array(result[0]["embedding"], dtype=np.float32)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine distance in [0, 2] between two embedding vectors."""
    a_norm = a / (np.linalg.norm(a) + 1e-8)
    b_norm = b / (np.linalg.norm(b) + 1e-8)
    return float(1.0 - np.dot(a_norm, b_norm))


def get_threshold() -> float:
    """Return the configured cosine-distance match threshold for `MODEL_NAME`."""
    return DEFAULT_THRESHOLDS.get(MODEL_NAME, 0.40)
