"""
Guided OpenCV webcam enrollment and image-file enrollment for TrueMark.

Walks a student through a five-pose capture sequence (straight, left, right,
chin up, chin down), verifying head orientation before computing and storing
each ArcFace embedding. Supports `--roll-no` and `--branch`.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

from . import database as db
from .camera import CameraUnavailableError, open_camera
from .config import APP_NAME, HOLD_FRAMES_REQUIRED, VALID_BRANCHES
from .face_detector import (
    FaceDetector,
    HeadPoseEstimator,
    align_face_crop,
    assess_frame_quality,
    match_landmarks_to_bbox,
)
from .face_embedder import get_embedding, warmup_embedder
from .model_loader import download_models, models_ready

POSE_SEQUENCE = [
    ("straight", "Look straight at the camera", lambda yaw, pitch: abs(yaw) < 12 and abs(pitch) < 12),
    ("left", "Turn your head slightly LEFT", lambda yaw, pitch: yaw < -12),
    ("right", "Turn your head slightly RIGHT", lambda yaw, pitch: yaw > 12),
    ("chin_up", "Tilt your chin UP slightly", lambda yaw, pitch: pitch < -8),
    ("chin_down", "Tilt your chin DOWN slightly", lambda yaw, pitch: pitch > 8),
]

WINDOW_TITLE = f"{APP_NAME} - Guided Enrollment"


def enroll_webcam(
    name: str,
    camera_index: int = 0,
    roll_no: str = "",
    branch: str = "",
    member_code: str = "",
    department: str = "",
) -> bool:
    """Run interactive webcam enrollment for `name`."""
    name = name.strip()
    if not name:
        print("Error: Student name cannot be empty.")
        return False

    eff_roll = db.normalize_roll_no(roll_no or member_code)
    eff_branch = db.normalize_branch(branch or department)
    if eff_branch and eff_branch not in VALID_BRANCHES:
        print(f"Error: Branch must be one of {', '.join(VALID_BRANCHES)}.")
        return False

    db.init_db()
    if not models_ready():
        download_models()

    try:
        person_id = db.add_person(name, roll_no=eff_roll, branch=eff_branch)
    except ValueError as exc:
        print(f"Error: {exc}")
        return False

    try:
        cap = open_camera(index=camera_index)
    except CameraUnavailableError as exc:
        print(f"\n[{APP_NAME}] {exc}")
        return False

    detector = FaceDetector()
    pose_estimator = HeadPoseEstimator()
    warmup_embedder()

    print(
        f"[{APP_NAME}] Enrolling '{name}'"
        + (f" ({eff_roll} / {eff_branch})" if eff_roll or eff_branch else "")
        + ". Follow the on-screen prompts. Press 'q' to abort.\n"
    )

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

            if hold_count >= HOLD_FRAMES_REQUIRED:
                faces = detector.detect_all(frame, max_faces=1)
                if faces:
                    face = faces[0]
                    landmarked = pose_estimator.analyze_all(frame)
                    lm = match_landmarks_to_bbox(face["bbox"], landmarked)
                    landmarks = lm.get("landmarks") if lm else None
                    quality = assess_frame_quality(
                        frame, face["crop"], raw_bbox=face["raw_bbox"], pose=pose
                    )
                    if quality["passed"]:
                        aligned_crop = align_face_crop(
                            frame,
                            landmarks=landmarks,
                            raw_bbox=face["raw_bbox"],
                            fallback_crop=face["crop"],
                        )
                        embedding = get_embedding(aligned_crop)
                        db.add_embedding(person_id, embedding, pose_label=pose_label)
                        captured += 1
                        warn_txt = f" [note: {quality['warnings'][0]}]" if quality["warnings"] else ""
                        print(f"  Captured pose '{pose_label}' ({captured}/{len(POSE_SEQUENCE)}){warn_txt}")
                        pose_index += 1
                        hold_count = 0
                        time.sleep(0.4)
                    else:
                        hold_count = 0
                        cv2.putText(
                            display,
                            quality["hints"][0],
                            (20, 145),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2,
                        )

            cv2.imshow(WINDOW_TITLE, display)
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


def enroll_image(
    name: str,
    image_path: Path,
    pose_label: str = "straight",
    roll_no: str = "",
    branch: str = "",
    member_code: str = "",
    department: str = "",
) -> bool:
    """Enroll a single face image from disk into TrueMark."""
    name = name.strip()
    if not name:
        print("Error: Student name cannot be empty.")
        return False

    eff_roll = db.normalize_roll_no(roll_no or member_code)
    eff_branch = db.normalize_branch(branch or department)
    if eff_branch and eff_branch not in VALID_BRANCHES:
        print(f"Error: Branch must be one of {', '.join(VALID_BRANCHES)}.")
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
    pose_estimator = HeadPoseEstimator(num_faces=1)
    try:
        faces = detector.detect_all(frame, max_faces=1)
        landmarked = pose_estimator.analyze_all(frame) if faces else []
    finally:
        detector.close()
        pose_estimator.close()

    if not faces:
        print(f"Error: No face detected in {image_path}")
        return False

    face = faces[0]
    lm = match_landmarks_to_bbox(face["bbox"], landmarked)
    pose = lm["pose"] if lm else None
    landmarks = lm.get("landmarks") if lm else None
    quality = assess_frame_quality(frame, face["crop"], raw_bbox=face["raw_bbox"], pose=pose)
    if quality["warnings"]:
        print(f"[{APP_NAME}] Quality note for {image_path.name}: {'; '.join(quality['warnings'])}")

    try:
        person_id = db.add_person(name, roll_no=eff_roll, branch=eff_branch)
    except ValueError as exc:
        print(f"Error: {exc}")
        return False

    aligned_crop = align_face_crop(
        frame,
        landmarks=landmarks,
        raw_bbox=face["raw_bbox"],
        fallback_crop=face["crop"],
    )
    embedding = get_embedding(aligned_crop)
    db.add_embedding(person_id, embedding, pose_label=pose_label)
    print(f"[{APP_NAME}] Enrolled '{name}' from {image_path.name} (pose='{pose_label}').")
    return True


def _parse_cli(argv: list[str]):
    parser = argparse.ArgumentParser(description="TrueMark Enrollment CLI")
    parser.add_argument("name", help="Student full name")
    parser.add_argument("--image", type=Path, default=None, help="Optional image path")
    parser.add_argument("--pose", default="straight", help="Pose label for --image")
    parser.add_argument("--roll-no", "--code", dest="roll_no", default="", help="Student Roll No")
    parser.add_argument("--branch", "--dept", dest="branch", default="", help="Branch (CSD, CSM, CSE, MECH, ECE)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_cli(sys.argv[1:])
    if args.image is not None:
        success = enroll_image(
            args.name,
            args.image,
            pose_label=args.pose,
            roll_no=args.roll_no,
            branch=args.branch,
        )
    else:
        success = enroll_webcam(
            args.name,
            camera_index=args.camera,
            roll_no=args.roll_no,
            branch=args.branch,
        )
    sys.exit(0 if success else 1)
