"""
Standalone OpenCV live face recognition and attendance logging for TrueMark.
"""

import math

import cv2

from . import database as db
from .camera import CameraUnavailableError, open_camera
from .config import (
    APP_NAME,
    CAPTURE_HEIGHT,
    CAPTURE_WIDTH,
    MARGIN_RATIO,
    MAX_FACES_PER_FRAME,
    MIN_RUNNER_UP_MARGIN,
    RECOGNITION_CONFIRM_COUNT,
    RECOGNITION_EVERY_N_FRAMES,
    VERIFIED_REEMBED_COOLDOWN_SECONDS,
)
from .face_detector import (
    FaceDetector,
    HeadPoseEstimator,
    align_face_crop,
    assess_recognition_quality,
    match_landmarks_to_bbox,
)
from .face_embedder import EmbeddingCache, cosine_distance, get_embedding, warmup_embedder
from .liveness import LivenessVerifier
from .model_loader import download_models, models_ready
from .spoof_detector import MobileScreenSpoofDetector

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
    """Start the standalone OpenCV recognition window with privacy-safe HUD."""
    db.init_db()
    if not models_ready():
        download_models()

    cache = EmbeddingCache()
    cache.get_or_load(db.get_all_embeddings_with_meta, current_epoch=db.get_cache_epoch())
    if not db.count_people():
        print(f"[{APP_NAME}] No enrolled members found. Enroll someone first.")
        return

    try:
        cap = open_camera(index=camera_index, width=CAPTURE_WIDTH, height=CAPTURE_HEIGHT)
    except CameraUnavailableError as exc:
        print(f"\n[{APP_NAME}] {exc}")
        return

    settings = db.get_settings()
    threshold = float(settings["recognition_threshold"])
    liveness_required = bool(settings["liveness_required"])
    spoof_shield_enabled = bool(settings.get("spoof_shield_enabled", True))
    spoof_sensitivity = str(settings.get("spoof_sensitivity", "balanced"))

    detector = FaceDetector()
    pose_estimator = HeadPoseEstimator(num_faces=MAX_FACES_PER_FRAME)
    liveness = LivenessVerifier()
    spoof_detector = MobileScreenSpoofDetector()
    warmup_embedder()

    print(
        f"[{APP_NAME}] Live recognition started "
        f"(threshold={threshold:.2f}, liveness={'strict' if liveness_required else 'kiosk'}, "
        f"screen_shield={'on:' + spoof_sensitivity if spoof_shield_enabled else 'off'}). "
        "Press 'q' to quit."
    )

    frame_count = 0
    failed_reads = 0
    last_overlays = []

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
            h, w = frame.shape[:2]
            diag = math.hypot(w, h)

            faces = detector.detect_all(frame, max_faces=MAX_FACES_PER_FRAME)
            landmarked = pose_estimator.analyze_all(frame) if faces else []
            display = frame.copy()

            if faces:
                if frame_count % RECOGNITION_EVERY_N_FRAMES == 0 or not last_overlays:
                    new_overlays = []
                    for face in faces:
                        bbox = face["bbox"]
                        raw_bbox = face.get("raw_bbox")
                        lm = match_landmarks_to_bbox(bbox, landmarked)
                        track_id = liveness.match_or_create_track(
                            "cli", bbox, diag, num_faces=len(faces)
                        )
                        live = liveness.update(
                            "cli",
                            track_id,
                            ear=lm["ear"] if lm else None,
                            yaw=lm["yaw"] if lm else None,
                            pitch=lm["pitch"] if lm else None,
                        )
                        if spoof_shield_enabled:
                            spoof_res = spoof_detector.evaluate(
                                frame,
                                bbox=bbox,
                                raw_bbox=raw_bbox,
                                landmarks=lm.get("landmarks") if lm else None,
                                session_id="cli",
                                track_id=track_id,
                                sensitivity=spoof_sensitivity,
                            )
                        else:
                            spoof_res = {"is_spoof": False, "borderline": False, "triggers": [], "spoof_score": 0.0}

                        if spoof_res["is_spoof"]:
                            liveness.invalidate_track_verification("cli", track_id)
                            if liveness.should_log_spoof("cli", track_id):
                                db.log_spoof_attempt(
                                    spoof_score=spoof_res["spoof_score"],
                                    triggers=spoof_res["triggers"],
                                    sensitivity=spoof_sensitivity,
                                    mode="strict" if liveness_required else "kiosk",
                                )
                            new_overlays.append((bbox, "SPOOF BLOCKED - PHONE / PHOTO", (0, 0, 255)))
                            continue

                        need_liveness = liveness_required or bool(spoof_res["borderline"])
                        recent = liveness.get_recent_verification("cli", track_id, bbox)
                        if (
                            recent is not None
                            and not (need_liveness and not live.liveness_verified)
                        ):
                            scan = db.process_attendance_scan(
                                recent["person_id"],
                                confidence=recent["person_meta"]["confidence_pct"],
                                liveness_verified=live.liveness_verified,
                                method="face",
                            )
                            tag = (
                                "Marked"
                                if scan["state"] == "marked"
                                else f"Already Marked ({scan['marked_time']})"
                            )
                            meta = recent["person_meta"]
                            code_part = f" [{meta['roll_no']}]" if meta["roll_no"] else ""
                            label = f"{meta['name']}{code_part} - {tag}"
                            color = (129, 185, 16) if scan["state"] == "marked" else (248, 189, 56)
                            new_overlays.append((bbox, label, color))
                            continue

                        if need_liveness and not live.liveness_verified:
                            new_overlays.append((bbox, live.challenge_prompt, (0, 180, 255)))
                            continue

                        rq = assess_recognition_quality(
                            frame,
                            face["crop"],
                            raw_bbox=raw_bbox,
                            pose=lm["pose"] if lm else None,
                        )
                        if not rq["passed"]:
                            new_overlays.append((bbox, rq["guidance"], (0, 180, 255)))
                            continue

                        aligned_crop = align_face_crop(
                            frame,
                            landmarks=lm.get("landmarks") if lm else None,
                            raw_bbox=raw_bbox,
                            fallback_crop=face["crop"],
                        )
                        embedding = get_embedding(aligned_crop)
                        match = cache.match(
                            embedding,
                            threshold=threshold,
                            margin_ratio=MARGIN_RATIO,
                            min_margin_abs=MIN_RUNNER_UP_MARGIN,
                        )

                        if not match.get("matched"):
                            liveness.push_candidate("cli", track_id, None)
                            if match.get("uncertain"):
                                label = "Hold steady - verifying"
                                color = (0, 180, 255)
                            else:
                                label = "Unrecognized"
                                color = (0, 0, 255)
                        else:
                            cnt = liveness.push_candidate("cli", track_id, match["person_id"])
                            if cnt < RECOGNITION_CONFIRM_COUNT:
                                label = "Scanning..."
                                color = (0, 180, 255)
                            else:
                                scan = db.process_attendance_scan(
                                    match["person_id"],
                                    confidence=match["confidence_pct"],
                                    liveness_verified=live.liveness_verified,
                                    method="face",
                                )
                                person_meta = {
                                    "name": match["name"],
                                    "roll_no": match["roll_no"],
                                    "branch": match["branch"],
                                    "confidence_pct": match["confidence_pct"],
                                }
                                liveness.mark_track_verified(
                                    "cli",
                                    track_id,
                                    match["person_id"],
                                    person_meta,
                                    scan,
                                    cooldown_seconds=VERIFIED_REEMBED_COOLDOWN_SECONDS,
                                )
                                tag = (
                                    "Marked"
                                    if scan["state"] == "marked"
                                    else f"Already Marked ({scan['marked_time']})"
                                )
                                code_part = f" [{match['roll_no']}]" if match["roll_no"] else ""
                                label = f"{match['name']}{code_part} - {tag}"
                                color = (129, 185, 16) if scan["state"] == "marked" else (248, 189, 56)
                        new_overlays.append((bbox, label, color))
                    last_overlays = new_overlays

                for bbox, label, color in last_overlays:
                    x1, y1, x2, y2 = bbox
                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        display,
                        label,
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                    )
            else:
                last_overlays = []

            cv2.imshow(WINDOW_TITLE, display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        pose_estimator.close()


if __name__ == "__main__":
    run_recognition()
