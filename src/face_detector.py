"""
Face detection and head-pose estimation built on MediaPipe's Tasks API.

Uses Vision Tasks (`FaceDetector` and `FaceLandmarker`) for compatibility with
modern protobuf releases and direct 3D facial transformation matrix output.
"""

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from .config import DETECTOR_MODEL_PATH, LANDMARKER_MODEL_PATH


def _require_model(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing VisionAttend model file: {path}\n"
            "Run `python main.py setup-models` (requires internet access) first."
        )


def _to_mp_image(frame_bgr: np.ndarray) -> mp.Image:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


class FaceDetector:
    """Detects faces in BGR frames and crops the largest subject with margin."""

    def __init__(self, min_detection_confidence: float = 0.6):
        _require_model(DETECTOR_MODEL_PATH)
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(DETECTOR_MODEL_PATH)),
            min_detection_confidence=min_detection_confidence,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def detect_and_crop(self, frame_bgr: np.ndarray, margin: float = 0.25):
        """
        Return `(crop_bgr, bbox)` for the largest detected face, or `(None, None)`.
        `bbox` is `(x1, y1, x2, y2)` in pixel coordinates.
        """
        h, w = frame_bgr.shape[:2]
        result = self._detector.detect(_to_mp_image(frame_bgr))

        if not result.detections:
            return None, None

        best = max(
            result.detections,
            key=lambda d: d.bounding_box.width * d.bounding_box.height,
        )
        box = best.bounding_box
        mx, my = int(box.width * margin), int(box.height * margin)

        x1 = max(0, box.origin_x - mx)
        y1 = max(0, box.origin_y - my)
        x2 = min(w, box.origin_x + box.width + mx)
        y2 = min(h, box.origin_y + box.height + my)

        if x2 <= x1 or y2 <= y1:
            return None, None

        crop = frame_bgr[y1:y2, x1:x2]
        return crop, (x1, y1, x2, y2)

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        self._detector.close()


class HeadPoseEstimator:
    """Estimates head yaw, pitch, and roll angles in degrees from facial landmarks."""

    def __init__(self):
        _require_model(LANDMARKER_MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(LANDMARKER_MODEL_PATH)),
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def estimate(self, frame_bgr: np.ndarray):
        """
        Return `(yaw, pitch, roll)` in degrees, or `None` if no face is found.
        """
        result = self._landmarker.detect(_to_mp_image(frame_bgr))

        if not result.facial_transformation_matrixes:
            return None

        # 4x4 homogeneous transform from FaceLandmarker; top-left 3x3 is rotation.
        matrix = np.array(result.facial_transformation_matrixes[0], dtype=np.float64)
        rotation_mat = matrix[:3, :3]

        pose_mat = cv2.hconcat((rotation_mat, np.zeros((3, 1))))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
        pitch, yaw, roll = [float(a) for a in euler_angles.ravel()]
        return yaw, pitch, roll

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        self._landmarker.close()
