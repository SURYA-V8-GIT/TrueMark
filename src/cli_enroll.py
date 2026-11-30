"""
Guided OpenCV webcam enrollment and image-file enrollment for VisionAttend.

Walks a member through a five-pose capture sequence (straight, left, right,
chin up, chin down), verifying head orientation before computing and storing
each ArcFace embedding.
"""

import sys
import time
from pathlib import Path

import cv2

from . import database as db
from .camera import CameraUnavailableError, open_camera
from .config import APP_NAME, HOLD_FRAMES_REQUIRED
from .face_detector import FaceDetector, HeadPoseEstimator
from .face_embedder import get_embedding
from .model_loader import download_models, models_ready

POSE_SEQUENCE = [
    ("straight", "Look straight at the camera", lambda yaw, pitch: abs(yaw) < 10 and abs(pitch) < 10),
    ("left", "Turn your head slightly LEFT", lambda yaw, pitch: yaw < -15),
    ("right", "Turn your head slightly RIGHT", lambda yaw, pitch: yaw > 15),
    ("chin_up", "Tilt your chin UP slightly", lambda yaw, pitch: pitch < -10),
    ("chin_down", "Tilt your chin DOWN slightly", lambda yaw, pitch: pitch > 10),
]

WINDOW_TITLE = f"{APP_NAME} - Guided Enrollment"


def enroll_webcam(name: str, camera_index: int = 0) -> bool:
    """Run interactive webcam enrollment for `name`."""
    name = name.strip()
    if not name:
        print("Error: Member name cannot be empty.")
        return False

    db.init_db()
    if not models_ready():
        download_models()

    try:
        cap = open_camera(index=camera_index)
    except CameraUnavailableError as exc:
        print(f"\n[{APP_NAME}] {exc}")
        return False

    person_id = db.add_person(name)
    detector = FaceDetector()
    pose_estimator = HeadPoseEstimator()

    print(f"[{APP_NAME}] Enrolling '{name}'. Follow the on-screen prompts. Press 'q' to abort.\n")

    pose_index = 0
    hold_count = 0
    captured = 0
    failed_reads = 0

    try:
        while pose_index < len(POSE_SEQUENCE):
            ret, frame = cap.read()
            if not ret:
                failed_reads += 1
                if failed_reads > 30:
                    print(f"[{APP_NAME}] Webcam stream interrupted.")
                    break
                continue
            failed_reads = 0

            frame = cv2.flip(frame, 1)
            pose_label, instruction, condition = POSE_SEQUENCE[pose_index]
            pose = pose_estimator.estimate(frame)

            status = "No face detected"
            if pose is not None:
                yaw, pitch, _roll = pose
                if condition(yaw, pitch):
                    hold_count += 1
                    status = f"Hold steady... {hold_count}/{HOLD_FRAMES_REQUIRED}"
                else:
                    hold_count = 0
                    status = f"yaw={yaw:.1f}  pitch={pitch:.1f}"

            display = frame.copy()
            cv2.putText(display, instruction, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (56, 189, 248), 2)
            cv2.putText(display, status, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (16, 185, 129), 2)
            cv2.putText(
                display,
                f"{APP_NAME} | Captured: {captured}/{len(POSE_SEQUENCE)}",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (241, 245, 249),
                2,
            )
            cv2.imshow(WINDOW_TITLE, display)

            if hold_count >= HOLD_FRAMES_REQUIRED:
                crop, _bbox = detector.detect_and_crop(frame)
                if crop is not None and crop.size > 0:
                    embedding = get_embedding(crop)
                    db.add_embedding(person_id, embedding, pose_label=pose_label)
                    captured += 1
                    print(f"  Captured pose '{pose_label}' ({captured}/{len(POSE_SEQUENCE)})")
                    pose_index += 1
                    hold_count = 0
                    time.sleep(0.6)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Enrollment aborted by user.")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        pose_estimator.close()

    if captured == len(POSE_SEQUENCE):
        print(f"\n[{APP_NAME}] Enrollment complete for '{name}' - {captured} embeddings stored.")
        return True

    print(f"\n[{APP_NAME}] Enrollment incomplete for '{name}' - {captured}/{len(POSE_SEQUENCE)} poses captured.")
    return False


def enroll_image(name: str, image_path: Path, pose_label: str = "straight") -> bool:
    """Enroll a single face image from disk into VisionAttend."""
    name = name.strip()
    if not name:
        print("Error: Member name cannot be empty.")
        return False

    if not image_path.exists():
        print(f"Error: Image file not found: {image_path}")
        return False

    db.init_db()
    if not models_ready():
        download_models()

    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Error: Could not read image file: {image_path}")
        return False

    detector = FaceDetector()
    try:
        crop, _bbox = detector.detect_and_crop(frame)
    finally:
        detector.close()

    if crop is None or crop.size == 0:
        print(f"Error: No face detected in {image_path}")
        return False

    person_id = db.add_person(name)
    embedding = get_embedding(crop)
    db.add_embedding(person_id, embedding, pose_label=pose_label)
    print(f"[{APP_NAME}] Enrolled '{name}' from {image_path.name} (pose='{pose_label}').")
    return True


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print('Usage: python main.py enroll "Full Name"')
        sys.exit(1)
    success = enroll_webcam(sys.argv[1])
    sys.exit(0 if success else 1)
