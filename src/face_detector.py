"""
Face detection, landmark/EAR extraction, CLAHE lighting normalization, head-pose
estimation, and lightweight enrollment quality checks built on MediaPipe Tasks.
"""

import math
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from .config import (
    ALIGNED_FACE_SIZE,
    CLAHE_BRIGHT_THRESHOLD,
    CLAHE_DARK_THRESHOLD,
    DETECTION_MAX_WIDTH,
    DETECTOR_MODEL_PATH,
    LANDMARKER_MODEL_PATH,
    LEFT_EYE_LANDMARKS,
    MAX_FACES_PER_FRAME,
    MIN_FACE_WIDTH_PX,
    QUALITY_WARN_BLUR_VARIANCE,
    RECOGNITION_MAX_BRIGHTNESS,
    RECOGNITION_MAX_PITCH_DEG,
    RECOGNITION_MAX_ROLL_DEG,
    RECOGNITION_MAX_YAW_DEG,
    RECOGNITION_MIN_BLUR_VARIANCE,
    RECOGNITION_MIN_BRIGHTNESS,
    RECOGNITION_MIN_CONTRAST,
    RECOGNITION_MIN_FACE_PX,
    RIGHT_EYE_LANDMARKS,
)
from .liveness import extract_ears_from_landmarks


def _require_model(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing TrueMark model file: {path}\n"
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
    Apply gentle LAB L-channel CLAHE when a face crop is dim (< 65) or harsh (> 210),
    capping clip limit on dark/low-contrast frames to avoid amplifying sensor noise.
    Returns `(processed_bgr, clahe_applied, mean_brightness)`.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr, False, 0.0
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    mean_l = float(np.mean(l_chan))
    if mean_l < CLAHE_DARK_THRESHOLD or mean_l > CLAHE_BRIGHT_THRESHOLD:
        std_l = float(np.std(l_chan))
        if mean_l < CLAHE_DARK_THRESHOLD:
            clip_limit = 1.2 if (mean_l < 35.0 or std_l < 12.0) else 1.5
        else:
            clip_limit = 1.8
        tile_grid = (4, 4) if min(crop_bgr.shape[:2]) <= 160 else (8, 8)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
        l_norm = clahe.apply(l_chan)
        merged = cv2.merge((l_norm, a_chan, b_chan))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), True, mean_l
    return crop_bgr, False, mean_l


def _point_xy(landmark, width: int, height: int) -> tuple[float, float]:
    if hasattr(landmark, "x") and hasattr(landmark, "y"):
        return float(landmark.x) * width, float(landmark.y) * height
    return float(landmark[0]) * width, float(landmark[1]) * height


def extract_eye_centers(
    landmarks,
    frame_width: int,
    frame_height: int,
) -> Optional[tuple[tuple[float, float], tuple[float, float]]]:
    """
    Compute `(left_eye_xy, right_eye_xy)` in image pixels from MediaPipe eye landmarks,
    ordered viewer-left first, or return None if landmarks are missing/degenerate.
    """
    if landmarks is None or frame_width <= 0 or frame_height <= 0:
        return None
    req_len = max(max(LEFT_EYE_LANDMARKS), max(RIGHT_EYE_LANDMARKS)) + 1
    if len(landmarks) < req_len:
        return None

    l_pts = [_point_xy(landmarks[i], frame_width, frame_height) for i in LEFT_EYE_LANDMARKS]
    r_pts = [_point_xy(landmarks[i], frame_width, frame_height) for i in RIGHT_EYE_LANDMARKS]

    lx = sum(p[0] for p in l_pts) / len(l_pts)
    ly = sum(p[1] for p in l_pts) / len(l_pts)
    rx = sum(p[0] for p in r_pts) / len(r_pts)
    ry = sum(p[1] for p in r_pts) / len(r_pts)

    if lx > rx:
        lx, ly, rx, ry = rx, ry, lx, ly

    if math.hypot(rx - lx, ry - ly) < 6.0:
        return None
    return (lx, ly), (rx, ry)


def align_face_crop(
    frame_bgr: np.ndarray,
    landmarks=None,
    raw_bbox: Optional[tuple[int, int, int, int]] = None,
    fallback_crop: Optional[np.ndarray] = None,
    output_size: int = ALIGNED_FACE_SIZE,
) -> np.ndarray:
    """
    Produce a canonical `(output_size, output_size, 3)` BGR face crop using fast
    2D affine eye-level alignment from MediaPipe eye centers, falling back to a
    tight box crop when landmarks are unavailable.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        if fallback_crop is not None and fallback_crop.size > 0:
            return cv2.resize(fallback_crop, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
        return np.zeros((output_size, output_size, 3), dtype=np.uint8)

    h, w = frame_bgr.shape[:2]
    eyes = extract_eye_centers(landmarks, w, h)
    if eyes is not None:
        (lx, ly), (rx, ry) = eyes
        dx = rx - lx
        dy = ry - ly
        dist = math.hypot(dx, dy)
        if dist >= 6.0:
            scale_ref = output_size / 112.0
            dst_lx = 38.2946 * scale_ref
            dst_rx = 73.7054 * scale_ref
            dst_ly = 51.6000 * scale_ref
            desired_dist = dst_rx - dst_lx
            scale = desired_dist / dist
            cos_a = (dx / dist) * scale
            sin_a = (dy / dist) * scale
            tx = dst_lx - (cos_a * lx + sin_a * ly)
            ty = dst_ly - (-sin_a * lx + cos_a * ly)
            mat = np.array(
                [[cos_a, sin_a, tx], [-sin_a, cos_a, ty]],
                dtype=np.float32,
            )
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            return cv2.warpAffine(
                frame_bgr,
                mat,
                (output_size, output_size),
                flags=interp,
                borderMode=cv2.BORDER_REPLICATE,
            )

    crop = None
    if raw_bbox is not None:
        rx1, ry1, rx2, ry2 = raw_bbox
        bw = max(1, rx2 - rx1)
        bh = max(1, ry2 - ry1)
        pad_x = int(round(bw * 0.08))
        pad_y = int(round(bh * 0.08))
        cx1 = max(0, rx1 - pad_x)
        cy1 = max(0, ry1 - pad_y)
        cx2 = min(w, rx2 + pad_x)
        cy2 = min(h, ry2 + pad_y)
        if cx2 > cx1 and cy2 > cy1:
            crop = frame_bgr[cy1:cy2, cx1:cx2]

    if crop is None or crop.size == 0:
        crop = fallback_crop if (fallback_crop is not None and fallback_crop.size > 0) else frame_bgr

    interp = cv2.INTER_AREA if min(crop.shape[:2]) > output_size else cv2.INTER_LINEAR
    return cv2.resize(crop, (output_size, output_size), interpolation=interp)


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


def assess_recognition_quality(
    frame_bgr: np.ndarray,
    crop_bgr: np.ndarray,
    raw_bbox: Optional[tuple[int, int, int, int]] = None,
    pose: Optional[tuple[float, float, float]] = None,
) -> dict:
    """
    Pre-recognition quality gate run before ArcFace inference on live frames.

    Validates face size, moderate head pose bounds, brightness/contrast sanity,
    and Laplacian sharpness, returning neutral user guidance when rejected so
    poor frames never trigger false "Unrecognized" flashes or bad embeddings.
    """
    fh, fw = frame_bgr.shape[:2]
    _ = (fh, fw)
    if raw_bbox is not None:
        rx1, ry1, rx2, ry2 = raw_bbox
        face_w = max(0, int(rx2) - int(rx1))
        face_h = max(0, int(ry2) - int(ry1))
    elif crop_bgr is not None and crop_bgr.size > 0:
        face_h, face_w = crop_bgr.shape[:2]
    else:
        face_w, face_h = 0, 0

    eval_crop = crop_bgr
    if crop_bgr is not None and crop_bgr.size > 0:
        ch, cw = crop_bgr.shape[:2]
        if ch >= 48 and cw >= 48:
            my = int(ch * 0.14)
            mx = int(cw * 0.14)
            inner = crop_bgr[my : ch - my, mx : cw - mx]
            if inner.size > 0 and inner.shape[0] >= 24 and inner.shape[1] >= 24:
                eval_crop = inner

    if eval_crop is None or eval_crop.size == 0:
        return {
            "passed": False,
            "reason": "too_small",
            "guidance": "Move closer",
            "sharpness": 0.0,
            "brightness": 0.0,
            "contrast": 0.0,
            "face_width_px": int(face_w),
            "face_height_px": int(face_h),
        }

    gray = cv2.cvtColor(eval_crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    size_ok = face_w >= RECOGNITION_MIN_FACE_PX and face_h >= RECOGNITION_MIN_FACE_PX
    pose_ok = True
    if pose is not None:
        yaw, pitch, roll = float(pose[0]), float(pose[1]), float(pose[2])
        pose_ok = (
            abs(yaw) <= RECOGNITION_MAX_YAW_DEG
            and abs(pitch) <= RECOGNITION_MAX_PITCH_DEG
            and abs(roll) <= RECOGNITION_MAX_ROLL_DEG
        )

    reason = None
    guidance = "OK"
    if not size_ok:
        reason = "too_small"
        guidance = "Move closer"
    elif not pose_ok:
        reason = "pose_extreme"
        guidance = "Face camera"
    elif brightness < RECOGNITION_MIN_BRIGHTNESS:
        reason = "too_dark"
        guidance = "Improve lighting"
    elif brightness > RECOGNITION_MAX_BRIGHTNESS:
        reason = "too_bright"
        guidance = "Reduce glare"
    elif contrast < RECOGNITION_MIN_CONTRAST:
        reason = "low_contrast"
        guidance = "Improve lighting"
    elif sharpness < RECOGNITION_MIN_BLUR_VARIANCE:
        reason = "blurry"
        guidance = "Hold still"

    return {
        "passed": reason is None,
        "reason": reason,
        "guidance": guidance,
        "sharpness": round(sharpness, 1),
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "face_width_px": int(face_w),
        "face_height_px": int(face_h),
        "yaw": round(float(pose[0]), 1) if pose is not None else None,
        "pitch": round(float(pose[1]), 1) if pose is not None else None,
        "roll": round(float(pose[2]), 1) if pose is not None else None,
    }
