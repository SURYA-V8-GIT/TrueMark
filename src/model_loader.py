"""
Download utility for MediaPipe Tasks model weights required by TrueMark.

Models saved into ./models/:
  - blaze_face_short_range.tflite (~230 KB) for fast face bounding boxes
  - face_landmarker.task (~3.5 MB) for facial landmarks and head-pose estimation
"""

import urllib.request
from pathlib import Path

from .config import DETECTOR_MODEL_PATH, LANDMARKER_MODEL_PATH, MODELS_DIR

MODEL_URLS = {
    DETECTOR_MODEL_PATH.name: (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    ),
    LANDMARKER_MODEL_PATH.name: (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
}


def models_ready() -> bool:
    """Return True when all required MediaPipe model files exist on disk."""
    return DETECTOR_MODEL_PATH.exists() and LANDMARKER_MODEL_PATH.exists()


def download_models(quiet: bool = False) -> Path:
    """Download any missing MediaPipe model files into `MODELS_DIR`."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in MODEL_URLS.items():
        dest = MODELS_DIR / filename
        if dest.exists():
            if not quiet:
                print(f"  [ok] {filename} already present, skipping.")
            continue
        if not quiet:
            print(f"  Downloading {filename} ...")
        urllib.request.urlretrieve(url, dest)
        if not quiet:
            print(f"  [saved] {dest}")
    if not quiet:
        print(f"\nTrueMark models ready in {MODELS_DIR}")
    return MODELS_DIR


def warm_up_arcface():
    """Pre-warm the ArcFace model and TensorFlow graph with a dummy (112, 112, 3) uint8 pass."""
    from .face_embedder import warmup_embedder

    return warmup_embedder()


def warm_up_all_models(quiet: bool = True) -> None:
    """Ensure MediaPipe weights exist on disk and pre-warm ArcFace inference."""
    if not models_ready():
        download_models(quiet=quiet)
    warm_up_arcface()


if __name__ == "__main__":
    download_models()
