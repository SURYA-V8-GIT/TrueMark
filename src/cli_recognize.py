"""
Standalone OpenCV live face recognition and attendance logging for VisionAttend.
"""

import cv2

from . import database as db
from .camera import CameraUnavailableError, open_camera
from .config import (
    APP_NAME,
    CAPTURE_HEIGHT,
    CAPTURE_WIDTH,
    DEDUPE_MINUTES,
    RECOGNITION_EVERY_N_FRAMES,
)
from .face_detector import FaceDetector
from .face_embedder import cosine_distance, get_embedding, get_threshold
from .model_loader import download_models, models_ready

WINDOW_TITLE = f"{APP_NAME} - Live Recognition"


def best_match(query_embedding, stored_embeddings):
    """
    Compare `query_embedding` against every stored pose embedding and return
    `(person_id, name, distance)` for the closest match, or `None` if empty.
    """
    if not stored_embeddings:
        return None

    best = None
    for person_id, name, emb in stored_embeddings:
        dist = cosine_distance(query_embedding, emb)
        if best is None or dist < best[2]:
            best = (person_id, name, dist)
    return best


def run_recognition(camera_index: int = 0) -> None:
    """Start the standalone OpenCV recognition window."""
    db.init_db()
    if not models_ready():
        download_models()

    stored_embeddings = db.get_all_embeddings()
    if not stored_embeddings:
        print(f"[{APP_NAME}] No enrolled members found. Enroll someone first.")
        return

    try:
        cap = open_camera(index=camera_index, width=CAPTURE_WIDTH, height=CAPTURE_HEIGHT)
    except CameraUnavailableError as exc:
        print(f"\n[{APP_NAME}] {exc}")
        return

    threshold = get_threshold()
    detector = FaceDetector()

    print(f"[{APP_NAME}] Live recognition started (threshold={threshold:.2f}). Press 'q' to quit.")
    print("Tip: Re-run after enrolling new members to load updated embeddings.\n")

    frame_count = 0
    failed_reads = 0
    last_label = None
    last_color = (0, 0, 255)
    last_bbox = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                failed_reads += 1
                if failed_reads > 30:
                    print(f"[{APP_NAME}] Webcam stream interrupted.")
                    break
                continue
            failed_reads = 0

            frame = cv2.flip(frame, 1)
            frame_count += 1

            crop, bbox = detector.detect_and_crop(frame)
            display = frame.copy()

            if crop is not None and crop.size > 0:
                last_bbox = bbox

                if frame_count % RECOGNITION_EVERY_N_FRAMES == 0:
                    embedding = get_embedding(crop)
                    match = best_match(embedding, stored_embeddings)

                    if match is not None:
                        person_id, name, dist = match
                        if dist <= threshold:
                            logged = db.log_attendance(person_id, dedupe_minutes=DEDUPE_MINUTES)
                            last_label = f"{name} ({dist:.2f})" + ("  [logged]" if logged else "")
                            last_color = (16, 185, 129)
                        else:
                            last_label = f"Unknown (closest: {name} {dist:.2f})"
                            last_color = (0, 0, 255)

                if last_bbox is not None:
                    x1, y1, x2, y2 = last_bbox
                    cv2.rectangle(display, (x1, y1), (x2, y2), last_color, 2)
                    if last_label:
                        cv2.putText(
                            display,
                            last_label,
                            (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            last_color,
                            2,
                        )
            else:
                last_bbox = None
                last_label = None

            cv2.imshow(WINDOW_TITLE, display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    run_recognition()
