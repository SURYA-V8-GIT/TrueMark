"""
VisionAttend Flask web server and REST API.

Pages:
    GET /                     -> Live attendance analytics dashboard
    GET /enroll               -> Quality-gated enrollment & roster management
    GET /recognize            -> Multi-face live recognition HUD & anti-spoofing

API Endpoints:
    GET    /api/health                -> Health, startup warm-up & model readiness
    GET    /api/summary               -> Daily attendance KPI counts & rates
    GET    /api/attendance            -> ?date=YYYY-MM-DD full arrival/checkout log
    GET    /api/attendance/absent     -> ?date=YYYY-MM-DD absent enrolled members
    POST   /api/attendance/manual     -> Manual Present/Excused/Late admin override
    PUT    /api/attendance/<id>       -> Update attendance status
    DELETE /api/attendance/<id>       -> Delete attendance record
    GET    /api/attendance/trends     -> ?days=7 daily Present/Late/Absent breakdown
    GET    /api/attendance/export     -> CSV export (?date=... or ?start=...&end=...)
    GET    /api/settings              -> Read persisted attendance/liveness settings
    PUT    /api/settings              -> Update persisted settings
    GET    /api/roster                -> Enrolled members with 30d attendance stats
    POST   /api/enroll/quality        -> Real-time sharpness/lighting/pose feedback
    POST   /api/enroll/capture        -> Quality-gated pose capture & embedding save
    PUT    /api/people/<name>         -> Update member name, code, or department
    DELETE /api/people/<name>         -> Delete member, embeddings, and logs
    POST   /api/recognize/frame       -> Multi-face recognition + liveness + scan state
"""

import base64
import binascii
from datetime import datetime
import math
import threading
import time
from typing import Optional

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

from . import database as db
from .config import (
    APP_AUTHOR,
    APP_NAME,
    APP_TAGLINE,
    DEFAULT_HOST,
    DEFAULT_PORT,
    MARGIN_RATIO,
    MAX_FACES_PER_FRAME,
    RECOGNITION_CONFIRM_COUNT,
    TEMPLATES_DIR,
)
from .face_detector import (
    FaceDetector,
    HeadPoseEstimator,
    assess_frame_quality,
    match_landmarks_to_bbox,
)
from .face_embedder import EmbeddingCache, get_embedding, warmup_embedder
from .liveness import LivenessVerifier
from .model_loader import download_models, models_ready

app = Flask(__name__, template_folder=str(TEMPLATES_DIR))

_detector: Optional[FaceDetector] = None
_pose_estimator: Optional[HeadPoseEstimator] = None
_detector_lock = threading.RLock()

_embedding_cache = EmbeddingCache()
_liveness = LivenessVerifier()

_engine_lock = threading.RLock()
_engine_state = {
    "ready": False,
    "warming_up": False,
    "face_detector": False,
    "face_landmarker": False,
    "arcface": False,
    "error": None,
}


@app.context_processor
def inject_brand_metadata():
    """Provide VisionAttend branding variables to all HTML templates."""
    return {
        "app_name": APP_NAME,
        "app_tagline": APP_TAGLINE,
        "app_author": APP_AUTHOR,
    }


def _get_detector() -> FaceDetector:
    global _detector
    with _detector_lock:
        if _detector is None:
            _detector = FaceDetector()
            with _engine_lock:
                _engine_state["face_detector"] = True
        return _detector


def _get_pose_estimator() -> HeadPoseEstimator:
    global _pose_estimator
    with _detector_lock:
        if _pose_estimator is None:
            _pose_estimator = HeadPoseEstimator(num_faces=MAX_FACES_PER_FRAME)
            with _engine_lock:
                _engine_state["face_landmarker"] = True
        return _pose_estimator


def _stored_cache() -> dict[int, dict]:
    return _embedding_cache.get_or_load(
        db.get_all_embeddings_with_meta,
        current_epoch=db.get_cache_epoch(),
    )


def _invalidate_embeddings_cache() -> None:
    _embedding_cache.invalidate()


def _run_warmup() -> None:
    """Initialize MediaPipe models, load embedding cache, and run one ArcFace pass."""
    try:
        if not models_ready():
            download_models(quiet=True)
        _get_detector()
        _get_pose_estimator()
        _stored_cache()
        warmup_embedder()
        with _engine_lock:
            _engine_state["arcface"] = True
            _engine_state["ready"] = True
            _engine_state["warming_up"] = False
            _engine_state["error"] = None
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        with _engine_lock:
            _engine_state["warming_up"] = False
            _engine_state["error"] = str(exc)


def warm_up_models(async_mode: bool = True) -> Optional[threading.Thread]:
    """
    Warm up MediaPipe detectors and ArcFace weights so the first live scan
    executes with zero cold-start lag.
    """
    with _engine_lock:
        if _engine_state["ready"] or _engine_state["warming_up"]:
            return None
        _engine_state["warming_up"] = True
        _engine_state["error"] = None

    if not async_mode:
        _run_warmup()
        return None

    thread = threading.Thread(target=_run_warmup, name="visionattend-warmup", daemon=True)
    thread.start()
    return thread


def _decode_snapshot(data_url: str):
    """
    Decode a `data:image/jpeg;base64,...` string into a BGR OpenCV image,
    or return None if the payload cannot be decoded.
    """
    if not data_url:
        return None
    try:
        if "," in data_url:
            data_url = data_url.split(",", 1)[1]
        raw = base64.b64decode(data_url)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except (binascii.Error, ValueError):
        return None


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/enroll")
def enroll_page():
    return render_template("enroll.html")


@app.route("/recognize")
def recognize_page():
    return render_template("recognize.html")


# ---------------------------------------------------------------------------
# Health, Settings & Dashboard API
# ---------------------------------------------------------------------------


@app.route("/api/health")
def api_health():
    files_ok = models_ready()
    with _engine_lock:
        state = dict(_engine_state)
    return jsonify(
        {
            "ok": True,
            "app": APP_NAME,
            "author": APP_AUTHOR,
            "ready": state["ready"],
            "warming_up": state["warming_up"],
            "models_ready": files_ok,
            "models_loaded": {
                "files_present": files_ok,
                "face_detector": state["face_detector"],
                "face_landmarker": state["face_landmarker"],
                "arcface": state["arcface"],
            },
            "error": state["error"],
        }
    )


@app.route("/api/settings", methods=["GET"])
def api_get_settings():
    return jsonify(db.get_settings())


@app.route("/api/settings", methods=["PUT"])
def api_update_settings():
    payload = request.get_json(silent=True) or {}
    try:
        updated = db.update_settings(payload)
    except (ValueError, TypeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "settings": updated})


@app.route("/api/summary")
def api_summary():
    date_str = request.args.get("date") or datetime.now().date().isoformat()
    return jsonify(db.get_summary_stats(date_str=date_str))


@app.route("/api/attendance")
def api_attendance():
    date_str = request.args.get("date") or datetime.now().date().isoformat()
    return jsonify(db.get_attendance_for_date(date_str))


@app.route("/api/attendance/absent")
def api_attendance_absent():
    date_str = request.args.get("date") or datetime.now().date().isoformat()
    return jsonify(db.get_absent_for_date(date_str))


@app.route("/api/attendance/manual", methods=["POST"])
def api_attendance_manual():
    payload = request.get_json(silent=True) or {}
    person_id = payload.get("person_id")
    name = payload.get("name")
    date_str = payload.get("date") or datetime.now().date().isoformat()
    status = (payload.get("status") or "Present").strip()

    if person_id is None and not (name or "").strip():
        return jsonify({"ok": False, "error": "person_id or name is required."}), 400

    try:
        record = db.record_manual_attendance(
            person_id=person_id,
            name=name,
            date_str=date_str,
            status=status,
        )
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    if record is None:
        return jsonify({"ok": False, "error": "Member not found."}), 404
    return jsonify({"ok": True, "record": record})


@app.route("/api/attendance/<int:record_id>", methods=["PUT"])
def api_attendance_update(record_id: int):
    payload = request.get_json(silent=True) or {}
    status = (payload.get("status") or "").strip()
    try:
        updated = db.update_attendance_record(record_id, status)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    if not updated:
        return jsonify({"ok": False, "error": "Attendance record not found."}), 404
    return jsonify({"ok": True})


@app.route("/api/attendance/<int:record_id>", methods=["DELETE"])
def api_attendance_delete(record_id: int):
    deleted = db.delete_attendance_record(record_id)
    if not deleted:
        return jsonify({"ok": False, "error": "Attendance record not found."}), 404
    return jsonify({"ok": True})


@app.route("/api/attendance/trends")
def api_attendance_trends():
    try:
        days = int(request.args.get("days", 7))
    except ValueError:
        days = 7
    days = max(1, min(30, days))
    end_date = request.args.get("end") or datetime.now().date().isoformat()
    return jsonify(db.get_attendance_trends(days=days, end_date=end_date))


@app.route("/api/attendance/export")
def api_attendance_export():
    start_date = request.args.get("start")
    end_date = request.args.get("end")
    date_str = request.args.get("date") or datetime.now().date().isoformat()

    if start_date and end_date:
        csv_path, _count = db.export_attendance_csv(
            start_date=start_date, end_date=end_date
        )
    else:
        csv_path, _count = db.export_attendance_csv(date_str=date_str)

    return send_file(
        csv_path,
        mimetype="text/csv",
        as_attachment=True,
        download_name=csv_path.name,
    )


@app.route("/api/roster")
def api_roster():
    return jsonify(db.get_roster_with_stats())


# ---------------------------------------------------------------------------
# Enroll / Manage API
# ---------------------------------------------------------------------------


def _analyze_enroll_frame(frame: np.ndarray) -> tuple[Optional[np.ndarray], Optional[dict]]:
    """Detect primary face, estimate head pose, and run OpenCV quality checks."""
    with _detector_lock:
        faces = _get_detector().detect_all(frame, max_faces=1)
        if not faces:
            return None, None
        face = faces[0]
        landmarked = _get_pose_estimator().analyze_all(frame)

    lm = match_landmarks_to_bbox(face["bbox"], landmarked)
    pose = lm["pose"] if lm else None
    quality = assess_frame_quality(
        frame,
        face["crop"],
        raw_bbox=face["raw_bbox"],
        pose=pose,
    )
    return face["crop"], quality


@app.route("/api/enroll/quality", methods=["POST"])
def api_enroll_quality():
    payload = request.get_json(silent=True) or {}
    frame = _decode_snapshot(payload.get("image"))
    if frame is None:
        return jsonify({"ok": False, "error": "Could not decode image snapshot."}), 400

    crop, quality = _analyze_enroll_frame(frame)
    if crop is None or quality is None:
        return jsonify(
            {
                "ok": True,
                "face_detected": False,
                "quality": {
                    "passed": False,
                    "hints": ["No face detected — align inside guide"],
                },
            }
        )
    return jsonify({"ok": True, "face_detected": True, "quality": quality})


@app.route("/api/enroll/capture", methods=["POST"])
def api_enroll_capture():
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    pose_label = (payload.get("pose_label") or "").strip()
    member_code = (payload.get("member_code") or "").strip()
    department = (payload.get("department") or "").strip()
    image = payload.get("image")

    if not name:
        return jsonify({"ok": False, "error": "Name is required."}), 400

    frame = _decode_snapshot(image)
    if frame is None:
        return jsonify({"ok": False, "error": "Could not decode image snapshot."}), 400

    crop, quality = _analyze_enroll_frame(frame)
    if crop is None or crop.size == 0 or quality is None:
        return jsonify(
            {
                "ok": False,
                "error": "No face detected — center your face in frame and try again.",
                "quality": {"passed": False, "hints": ["No face detected"]},
            }
        ), 200

    if not quality["passed"]:
        return jsonify(
            {
                "ok": False,
                "error": quality["hints"][0],
                "quality": quality,
            }
        ), 200

    embedding = get_embedding(crop)
    person_id = db.add_person(name, member_code=member_code, department=department)
    db.add_embedding(person_id, embedding, pose_label=pose_label)
    _invalidate_embeddings_cache()

    embedding_count = len([e for e in db.get_all_embeddings() if e[0] == person_id])
    return jsonify(
        {
            "ok": True,
            "person_id": person_id,
            "embedding_count": embedding_count,
            "quality": quality,
        }
    )


@app.route("/api/people/<path:name>", methods=["PUT"])
def api_rename_person(name):
    payload = request.get_json(silent=True) or {}
    new_name = payload.get("new_name")
    member_code = payload.get("member_code")
    department = payload.get("department")

    if new_name is not None and not str(new_name).strip():
        return jsonify({"ok": False, "error": "New name cannot be empty."}), 400

    ok, err = db.update_person(
        name,
        new_name=str(new_name).strip() if new_name is not None else None,
        member_code=str(member_code).strip() if member_code is not None else None,
        department=str(department).strip() if department is not None else None,
    )
    if not ok:
        return jsonify({"ok": False, "error": err or "Could not update member."}), 400

    _invalidate_embeddings_cache()
    return jsonify({"ok": True})


@app.route("/api/people/<path:name>", methods=["DELETE"])
def api_delete_person(name):
    ok = db.delete_person(name)
    _invalidate_embeddings_cache()
    _liveness.clear_session()
    return jsonify({"ok": ok})


# ---------------------------------------------------------------------------
# Multi-Face Recognize API
# ---------------------------------------------------------------------------


@app.route("/api/recognize/frame", methods=["POST"])
def api_recognize_frame():
    t_start = time.perf_counter()
    payload = request.get_json(silent=True) or {}
    image = payload.get("image")
    session_id = str(payload.get("session_id") or "default")

    frame = _decode_snapshot(image)
    if frame is None:
        return jsonify({"ok": False, "error": "Could not decode image snapshot."}), 400

    h, w = frame.shape[:2]
    frame_diag = math.hypot(w, h)
    settings = db.get_settings()
    liveness_required = bool(settings["liveness_required"])
    threshold = float(settings["recognition_threshold"])

    cache = _stored_cache()
    if not cache:
        return jsonify(
            {
                "ok": True,
                "face_detected": False,
                "faces": [],
                "frame_width": w,
                "frame_height": h,
                "liveness_required": liveness_required,
                "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                "message": "No members enrolled yet.",
            }
        )

    with _detector_lock:
        detected = _get_detector().detect_all(frame, max_faces=MAX_FACES_PER_FRAME)
        landmarked = _get_pose_estimator().analyze_all(frame) if detected else []

    if not detected:
        return jsonify(
            {
                "ok": True,
                "face_detected": False,
                "faces": [],
                "frame_width": w,
                "frame_height": h,
                "liveness_required": liveness_required,
                "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            }
        )

    faces_out = []
    num_faces = len(detected)

    for face in detected:
        bbox = face["bbox"]
        crop = face["crop"]
        lm = match_landmarks_to_bbox(bbox, landmarked)
        ear = lm["ear"] if lm else None
        yaw = lm["yaw"] if lm else None
        pitch = lm["pitch"] if lm else None

        track_id = _liveness.match_or_create_track(
            session_id=session_id,
            bbox=bbox,
            frame_diag=frame_diag,
            num_faces=num_faces,
        )
        live = _liveness.update(
            session_id=session_id,
            track_id=track_id,
            ear=ear,
            yaw=yaw,
            pitch=pitch,
        )

        embedding = get_embedding(crop)
        match = _embedding_cache.match(
            embedding,
            threshold=threshold,
            margin_ratio=MARGIN_RATIO,
        )

        if match.get("uncertain"):
            _liveness.push_candidate(session_id, track_id, None, None)
            faces_out.append(
                {
                    "track_id": track_id,
                    "bbox": list(bbox),
                    "name": None,
                    "member_code": "",
                    "department": "",
                    "confidence_pct": match.get("confidence_pct", 0.0),
                    "distance": match.get("distance"),
                    "margin": match.get("margin"),
                    "margin_needed": match.get("margin_needed"),
                    "candidates": match.get("candidates", []),
                    "state": "uncertain",
                    "matched": False,
                    "uncertain": True,
                    "pending": False,
                    "logged": False,
                    "action": None,
                    "status": None,
                    "liveness_status": live.status,
                    "liveness_verified": live.liveness_verified,
                    "is_static": live.is_static,
                    "ear": live.ear,
                    "pose_variance": live.pose_variance,
                }
            )
            continue

        if not match.get("matched"):
            _liveness.push_candidate(session_id, track_id, None, None)
            faces_out.append(
                {
                    "track_id": track_id,
                    "bbox": list(bbox),
                    "name": "Unknown",
                    "member_code": "",
                    "department": "",
                    "confidence_pct": match.get("confidence_pct", 0.0),
                    "distance": match.get("distance"),
                    "state": "unknown",
                    "matched": False,
                    "uncertain": False,
                    "pending": False,
                    "logged": False,
                    "action": None,
                    "status": None,
                    "liveness_status": live.status,
                    "liveness_verified": live.liveness_verified,
                    "is_static": live.is_static,
                    "ear": live.ear,
                    "pose_variance": live.pose_variance,
                }
            )
            continue

        person_id = match["person_id"]
        name = match["name"]
        confirm_count = _liveness.push_candidate(session_id, track_id, person_id, name)
        confirmed = confirm_count >= RECOGNITION_CONFIRM_COUNT

        if not confirmed:
            faces_out.append(
                {
                    "track_id": track_id,
                    "bbox": list(bbox),
                    "name": name,
                    "member_code": match["member_code"],
                    "department": match["department"],
                    "confidence_pct": match["confidence_pct"],
                    "distance": match["distance"],
                    "confirm_count": confirm_count,
                    "confirm_needed": RECOGNITION_CONFIRM_COUNT,
                    "state": "pending",
                    "matched": False,
                    "uncertain": False,
                    "pending": True,
                    "logged": False,
                    "action": None,
                    "status": None,
                    "liveness_status": live.status,
                    "liveness_verified": live.liveness_verified,
                    "is_static": live.is_static,
                    "ear": live.ear,
                    "pose_variance": live.pose_variance,
                }
            )
            continue

        if liveness_required and not live.liveness_verified:
            faces_out.append(
                {
                    "track_id": track_id,
                    "bbox": list(bbox),
                    "name": name,
                    "member_code": match["member_code"],
                    "department": match["department"],
                    "confidence_pct": match["confidence_pct"],
                    "distance": match["distance"],
                    "confirm_count": confirm_count,
                    "confirm_needed": RECOGNITION_CONFIRM_COUNT,
                    "state": "blink_required",
                    "matched": False,
                    "uncertain": False,
                    "pending": True,
                    "logged": False,
                    "action": None,
                    "status": None,
                    "liveness_status": "blink_required",
                    "liveness_verified": False,
                    "is_static": live.is_static,
                    "ear": live.ear,
                    "pose_variance": live.pose_variance,
                }
            )
            continue

        scan = db.process_attendance_scan(
            person_id=person_id,
            confidence=match["confidence_pct"],
            liveness_verified=live.liveness_verified,
            method="face",
        )
        if scan["action"] == "checked_out":
            _liveness.consume_blink(session_id, track_id)

        faces_out.append(
            {
                "track_id": track_id,
                "bbox": list(bbox),
                "name": name,
                "member_code": match["member_code"],
                "department": match["department"],
                "confidence_pct": match["confidence_pct"],
                "distance": match["distance"],
                "confirm_count": confirm_count,
                "confirm_needed": RECOGNITION_CONFIRM_COUNT,
                "state": scan["action"],
                "matched": True,
                "uncertain": False,
                "pending": False,
                "logged": scan["logged"],
                "action": scan["action"],
                "status": scan["status"],
                "check_in_time": scan["check_in_time"],
                "check_out_time": scan["check_out_time"],
                "duration_minutes": scan["duration_minutes"],
                "cooldown_remaining": scan["cooldown_remaining"],
                "liveness_status": "verified" if live.liveness_verified else "kiosk_mode",
                "liveness_verified": live.liveness_verified,
                "is_static": live.is_static,
                "ear": live.ear,
                "pose_variance": live.pose_variance,
            }
        )

    primary = faces_out[0]
    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

    response = {
        "ok": True,
        "face_detected": True,
        "faces": faces_out,
        "frame_width": w,
        "frame_height": h,
        "liveness_required": liveness_required,
        "latency_ms": latency_ms,
        # Primary-face convenience fields for single-face clients
        "matched": primary["matched"],
        "pending": primary["pending"],
        "uncertain": primary["uncertain"],
        "name": primary["name"],
        "member_code": primary["member_code"],
        "confidence_pct": primary["confidence_pct"],
        "distance": primary["distance"],
        "logged": primary["logged"],
        "action": primary["action"],
        "status": primary["status"],
        "liveness_status": primary["liveness_status"],
        "liveness_verified": primary["liveness_verified"],
        "ear": primary["ear"],
        "confirm_count": primary.get("confirm_count"),
        "confirm_needed": primary.get("confirm_needed"),
        "candidates": primary.get("candidates"),
        "margin": primary.get("margin"),
        "margin_needed": primary.get("margin_needed"),
    }
    return jsonify(response)


def run_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    debug: bool = False,
) -> None:
    """Initialize database/models, warm up AI engine, and start Flask."""
    db.init_db()
    if not models_ready():
        print("MediaPipe face models not found locally - downloading...")
        download_models()

    warm_up_models(async_mode=True)

    print(f"\n  {APP_NAME} - {APP_TAGLINE} (Author: {APP_AUTHOR})")
    print(f"  Running on http://{host}:{port}\n")
    app.run(host=host, port=port, debug=debug, use_reloader=False)


if __name__ == "__main__":
    run_server()
