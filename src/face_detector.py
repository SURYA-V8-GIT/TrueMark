"""
Face detection, landmark/EAR extraction, CLAHE lighting normalization, head-pose
estimation, and lightweight enrollment quality checks built on MediaPipe Tasks.
"""

from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from .config import (
    CLAHE_BRIGHT_THRESHOLD,
    CLAHE_DARK_THRESHOLD,
    DETECTION_MAX_WIDTH,
    DETECTOR_MODEL_PATH,
    LANDMARKER_MODEL_PATH,
    MAX_FACES_PER_FRAME,
    MIN_FACE_WIDTH_PX,
    QUALITY_WARN_BLUR_VARIANCE,
)
from .liveness import extract_ears_from_landmarks


def _require_model(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing VisionAttend model file: {path}\n"
            "Run `python main.py setup-models` (requires internet access) first."
        )


def _to_mp_image(frame_bgr: np.ndarray) -> mp.Image:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def _downscale_for_detection(
    frame_bgr: np.ndarray,
    max_width: int = DETECTION_MAX_WIDTH,
) -> tuple[np.ndarray, float]:
    """Resize `frame_bgr` to at most `max_width` pixels wide for fast MediaPipe inference."""
    h, w = frame_bgr.shape[:2]
    if w <= max_width or w <= 0:
        return frame_bgr, 1.0
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame_bgr, (max_width, new_h), interpolation=cv2.INTER_LINEAR)
    return resized, scale


def normalize_lighting_clahe(crop_bgr: np.ndarray) -> tuple[np.ndarray, bool, float]:
    """
    Apply CLAHE to the LAB L-channel when a face crop is dim (< 65) or harsh (> 210).
    Returns `(processed_bgr, clahe_applied, mean_brightness)`.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr, False, 0.0
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    mean_l = float(np.mean(l_chan))
    if mean_l < CLAHE_DARK_THRESHOLD or mean_l > CLAHE_BRIGHT_THRESHOLD:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_norm = clahe.apply(l_chan)
        merged = cv2.merge((l_norm, a_chan, b_chan))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), True, mean_l
    return crop_bgr, False, mean_l


def _euler_from_matrix(matrix_raw) -> tuple[float, float, float]:
    """Extract (yaw, pitch, roll) in degrees from a 4x4 facial transform."""
    matrix = np.array(matrix_raw, dtype=np.float64)
    rotation_mat = matrix[:3, :3]
    pose_mat = cv2.hconcat((rotation_mat, np.zeros((3, 1))))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
    pitch, yaw, roll = [float(a) for a in euler_angles.ravel()]
    return yaw, pitch, roll


class FaceDetector:
    """Detects faces quickly on downscaled frames and crops from full resolution."""

    def __init__(self, min_detection_confidence: float = 0.6):
        _require_model(DETECTOR_MODEL_PATH)
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(DETECTOR_MODEL_PATH)),
            min_detection_confidence=min_detection_confidence,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def detect_all(
        self,
        frame_bgr: np.ndarray,
        margin: float = 0.25,
        max_faces: int = MAX_FACES_PER_FRAME,
    ) -> list[dict]:
        """
        Detect up to `max_faces` faces in `frame_bgr` (downscaled <= 480px for speed),
        skipping tiny background noise (< 40px wide), and crop from full-res input.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        small, scale = _downscale_for_detection(frame_bgr, DETECTION_MAX_WIDTH)
        inv_scale = 1.0 / scale if scale > 0 else 1.0

        result = self._detector.detect(_to_mp_image(small))
        if not result.detections:
            return []

        detections = sorted(
            result.detections,
            key=lambda d: d.bounding_box.width * d.bounding_box.height,
            reverse=True,
        )

        faces = []
        for det in detections:
            box = det.bounding_box
            raw_x = box.origin_x * inv_scale
            raw_y = box.origin_y * inv_scale
            raw_w = box.width * inv_scale
            raw_h = box.height * inv_scale

            if raw_w < MIN_FACE_WIDTH_PX or raw_h < MIN_FACE_WIDTH_PX:
                continue

            rx1 = max(0, int(round(raw_x)))
            ry1 = max(0, int(round(raw_y)))
            rx2 = min(w, int(round(raw_x + raw_w)))
            ry2 = min(h, int(round(raw_y + raw_h)))

            mx, my = int(round(raw_w * margin)), int(round(raw_h * margin))
            x1 = max(0, rx1 - mx)
            y1 = max(0, ry1 - my)
            x2 = min(w, rx2 + mx)
            y2 = min(h, ry2 + my)

            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            score = (
                float(det.categories[0].score)
                if getattr(det, "categories", None)
                else 1.0
            )
            faces.append(
                {
                    "crop": crop,
                    "bbox": (x1, y1, x2, y2),
                    "raw_bbox": (rx1, ry1, rx2, ry2),
                    "score": score,
                }
            )
            if len(faces) >= max_faces:
                break
        return faces

    def detect_and_crop(self, frame_bgr: np.ndarray, margin: float = 0.25):
        """
        Return `(crop_bgr, bbox)` for the largest detected face, or `(None, None)`.
        `bbox` is `(x1, y1, x2, y2)` in pixel coordinates.
        """
        faces = self.detect_all(frame_bgr, margin=margin, max_faces=1)
        if not faces:
            return None, None
        return faces[0]["crop"], faces[0]["bbox"]

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        self._detector.close()


class HeadPoseEstimator:
    """
    Extracts 478 facial landmarks, Eye Aspect Ratio (EAR), and 3D head orientation
    `(yaw, pitch, roll)` in degrees using MediaPipe FaceLandmarker.
    """

    def __init__(self, num_faces: int = 1):
        _require_model(LANDMARKER_MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(LANDMARKER_MODEL_PATH)),
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
            num_faces=num_faces,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def analyze_all(self, frame_bgr: np.ndarray) -> list[dict]:
        """
        Analyze all detected faces in `frame_bgr` (downscaled <= 480px for speed)
        and return landmark metrics mapped to original frame pixel dimensions.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        small, _ = _downscale_for_detection(frame_bgr, DETECTION_MAX_WIDTH)
        result = self._landmarker.detect(_to_mp_image(small))
        if not result.face_landmarks:
            return []

        matrices = result.facial_transformation_matrixes or []
        analyzed = []
        for idx, landmarks in enumerate(result.face_landmarks):
            xs = [float(lm.x) * w for lm in landmarks]
            ys = [float(lm.y) * h for lm in landmarks]
            lx1, lx2 = min(xs), max(xs)
            ly1, ly2 = min(ys), max(ys)
            cx = (lx1 + lx2) / 2.0
            cy = (ly1 + ly2) / 2.0

            avg_ear, left_ear, right_ear = extract_ears_from_landmarks(landmarks, w, h)
            if idx < len(matrices):
                yaw, pitch, roll = _euler_from_matrix(matrices[idx])
            else:
                yaw, pitch, roll = 0.0, 0.0, 0.0

            analyzed.append(
                {
                    "pose": (yaw, pitch, roll),
                    "yaw": yaw,
                    "pitch": pitch,
                    "roll": roll,
                    "ear": avg_ear,
                    "left_ear": left_ear,
                    "right_ear": right_ear,
                    "center": (cx, cy),
                    "bbox": (int(lx1), int(ly1), int(lx2), int(ly2)),
                    "landmarks": [
                        (float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0)))
                        for lm in landmarks
                    ],
                }
            )
        return analyzed

    def estimate(self, frame_bgr: np.ndarray):
        """
        Return `(yaw, pitch, roll)` in degrees for the primary face, or `None`.
        """
        small, _ = _downscale_for_detection(frame_bgr, DETECTION_MAX_WIDTH)
        result = self._landmarker.detect(_to_mp_image(small))
        if not result.facial_transformation_matrixes:
            return None
        return _euler_from_matrix(result.facial_transformation_matrixes[0])

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        self._landmarker.close()


def match_landmarks_to_bbox(
    bbox: tuple[int, int, int, int],
    landmarker_faces: list[dict],
) -> Optional[dict]:
    """Find the FaceLandmarker result whose center falls closest inside `bbox`."""
    if not landmarker_faces:
        return None
    x1, y1, x2, y2 = bbox
    bx = (x1 + x2) / 2.0
    by = (y1 + y2) / 2.0
    max_dist = max(abs(x2 - x1), abs(y2 - y1)) * 0.8

    best = None
    best_dist = float("inf")
    for item in landmarker_faces:
        cx, cy = item["center"]
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            dist = float(np.hypot(cx - bx, cy - by))
            if dist < best_dist:
                best_dist = dist
                best = item
    if best is not None:
        return best

    for item in landmarker_faces:
        cx, cy = item["center"]
        dist = float(np.hypot(cx - bx, cy - by))
        if dist <= max_dist and dist < best_dist:
            best_dist = dist
            best = item
    return best


def assess_frame_quality(
    frame_bgr: np.ndarray,
    crop_bgr: np.ndarray,
    raw_bbox: Optional[tuple[int, int, int, int]] = None,
    pose: Optional[tuple[float, float, float]] = None,
) -> dict:
    """
    Lightweight, frictionless enrollment quality telemetry.

    Allows close-up faces and normal webcam lighting (using CLAHE telemetry),
    only rejecting tiny background noise (< 40px) and issuing a gentle non-blocking
    warning if severe motion blur (Laplacian variance < 25.0) is detected.
    """
    frame_h, frame_w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    if raw_bbox is not None:
        rx1, ry1, rx2, ry2 = raw_bbox
        face_w = max(0, rx2 - rx1)
        face_h = max(0, ry2 - ry1)
    else:
        face_h, face_w = crop_bgr.shape[:2]

    face_ratio = max(face_w / max(frame_w, 1), face_h / max(frame_h, 1))
    size_ok = face_w >= MIN_FACE_WIDTH_PX and face_h >= MIN_FACE_WIDTH_PX

    hints = []
    warnings = []
    if not size_ok:
        hints.append("Face too small (< 40px) — move slightly closer")

    sharpness_ok = sharpness >= QUALITY_WARN_BLUR_VARIANCE
    if not sharpness_ok:
        warnings.append("Motion blur detected — hold steady for sharper embedding")

    if brightness < CLAHE_DARK_THRESHOLD:
        lighting_status = "dim_clahe"
    elif brightness > CLAHE_BRIGHT_THRESHOLD:
        lighting_status = "harsh_clahe"
    else:
        lighting_status = "ok"

    return {
        "passed": len(hints) == 0,
        "sharpness": round(sharpness, 1),
        "sharpness_ok": sharpness_ok,
        "brightness": round(brightness, 1),
        "lighting_status": lighting_status,
        "clahe_applied": lighting_status != "ok",
        "face_ratio": round(face_ratio, 3),
        "face_width_px": int(face_w),
        "size_ok": size_ok,
        "yaw": round(float(pose[0]), 1) if pose is not None else None,
        "pitch": round(float(pose[1]), 1) if pose is not None else None,
        "roll": round(float(pose[2]), 1) if pose is not None else None,
        "hints": hints,
        "warnings": warnings,
    }
