"""
VisionAttend Flask web server and REST API.

Pages:
    GET /                     -> Live attendance dashboard
    GET /enroll               -> Member enrollment and roster management
    GET /recognize            -> Live browser webcam recognition session

API Endpoints:
    GET    /api/health                -> Health and model readiness check
    GET    /api/summary               -> {present_today, enrolled, last_scan}
    GET    /api/attendance            -> ?date=YYYY-MM-DD, list of {name, timestamp}
    GET    /api/attendance/export     -> ?date=YYYY-MM-DD, downloads VisionAttend CSV
    GET    /api/roster                -> list of {name, embedding_count, last_seen, seen_today}
    POST   /api/enroll/capture        -> {name, pose_label, image} enroll one face pose
    PUT    /api/people/<name>         -> {new_name} rename an enrolled person
    DELETE /api/people/<name>         -> remove a person, embeddings, and attendance logs
    POST   /api/recognize/frame       -> {image} run recognition pass & log attendance
"""

import base64
import binascii
from collections import deque
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

from . import database as db
from .config import (
    APP_AUTHOR,
    APP_NAME,
    APP_TAGLINE,
    DEDUPE_MINUTES,
    DEFAULT_HOST,
    DEFAULT_PORT,
    MARGIN_RATIO,
    RECOGNITION_CONFIRM_COUNT,
    RECOGNITION_HISTORY_LEN,
    TEMPLATES_DIR,
)
from .face_detector import FaceDetector
from .face_embedder import cosine_distance, get_embedding, get_threshold
from .model_loader import download_models, models_ready

app = Flask(__name__, template_folder=str(TEMPLATES_DIR))

_detector: Optional[FaceDetector] = None
_embeddings_cache = None
_recent_candidates = deque(maxlen=RECOGNITION_HISTORY_LEN)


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
    if _detector is None:
        _detector = FaceDetector()
    return _detector


def _stored_embeddings():
    global _embeddings_cache
    if _embeddings_cache is None:
        _embeddings_cache = db.get_all_embeddings()
    return _embeddings_cache


def _invalidate_embeddings_cache() -> None:
    global _embeddings_cache
    _embeddings_cache = None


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


def _ranked_matches(query_embedding, stored_embeddings):
    """
    Return [(person_id, name, best_distance), ...] sorted closest-first using
    each enrolled person's closest stored pose embedding.
    """
    best_per_person = {}
    for person_id, name, emb in stored_embeddings:
        dist = cosine_distance(query_embedding, emb)
        if person_id not in best_per_person or dist < best_per_person[person_id][1]:
            best_per_person[person_id] = (name, dist)
    ranked = [(pid, name, dist) for pid, (name, dist) in best_per_person.items()]
    ranked.sort(key=lambda row: row[2])
    return ranked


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
# Health & Dashboard API
# ---------------------------------------------------------------------------


@app.route("/api/health")
def api_health():
    return jsonify(
        {
            "ok": True,
            "app": APP_NAME,
            "author": APP_AUTHOR,
            "models_ready": models_ready(),
        }
    )


@app.route("/api/summary")
def api_summary():
    today = datetime.now().date().isoformat()
    return jsonify(
        {
            "present_today": db.count_attendance_on(today),
            "enrolled": db.count_people(),
            "last_scan": db.get_last_scan_timestamp(),
        }
    )


@app.route("/api/attendance")
def api_attendance():
    date_str = request.args.get("date") or datetime.now().date().isoformat()
    return jsonify(db.get_attendance_for_date(date_str))


@app.route("/api/attendance/export")
def api_attendance_export():
    date_str = request.args.get("date") or datetime.now().date().isoformat()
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


@app.route("/api/enroll/capture", methods=["POST"])
def api_enroll_capture():
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    pose_label = (payload.get("pose_label") or "").strip()
    image = payload.get("image")

    if not name:
        return jsonify({"ok": False, "error": "Name is required."}), 400

    frame = _decode_snapshot(image)
    if frame is None:
        return jsonify({"ok": False, "error": "Could not decode image snapshot."}), 400

    crop, _bbox = _get_detector().detect_and_crop(frame)
    if crop is None or crop.size == 0:
        return jsonify(
            {
                "ok": False,
                "error": "No face detected — center your face in frame and try again.",
            }
        ), 200

    embedding = get_embedding(crop)
    person_id = db.add_person(name)
    db.add_embedding(person_id, embedding, pose_label=pose_label)
    _invalidate_embeddings_cache()

    embedding_count = len([e for e in db.get_all_embeddings() if e[0] == person_id])
    return jsonify({"ok": True, "person_id": person_id, "embedding_count": embedding_count})


@app.route("/api/people/<path:name>", methods=["PUT"])
def api_rename_person(name):
    payload = request.get_json(silent=True) or {}
    new_name = (payload.get("new_name") or "").strip()
    if not new_name:
        return jsonify({"ok": False, "error": "New name is required."}), 400

    ok = db.rename_person(name, new_name)
    if not ok:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "That name is already taken or the original entry was not found.",
                }
            ),
            400,
        )

    _invalidate_embeddings_cache()
    return jsonify({"ok": True})


@app.route("/api/people/<path:name>", methods=["DELETE"])
def api_delete_person(name):
    ok = db.delete_person(name)
    _invalidate_embeddings_cache()
    _recent_candidates.clear()
    return jsonify({"ok": ok})


# ---------------------------------------------------------------------------
# Recognize API
# ---------------------------------------------------------------------------


@app.route("/api/recognize/frame", methods=["POST"])
def api_recognize_frame():
    payload = request.get_json(silent=True) or {}
    image = payload.get("image")

    frame = _decode_snapshot(image)
    if frame is None:
        return jsonify({"ok": False, "error": "Could not decode image snapshot."}), 400

    stored = _stored_embeddings()
    if not stored:
        return jsonify(
            {
                "ok": True,
                "face_detected": False,
                "message": "No members enrolled yet.",
            }
        )

    crop, _bbox = _get_detector().detect_and_crop(frame)
    if crop is None or crop.size == 0:
        _recent_candidates.clear()
        return jsonify({"ok": True, "face_detected": False})

    embedding = get_embedding(crop)
    ranked = _ranked_matches(embedding, stored)
    threshold = get_threshold()

    if not ranked:
        return jsonify({"ok": True, "face_detected": True, "matched": False})

    person_id, name, dist = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    margin = (runner_up[2] - dist) if runner_up else None

    if dist > threshold:
        _recent_candidates.clear()
        return jsonify(
            {
                "ok": True,
                "face_detected": True,
                "matched": False,
                "distance": round(float(dist), 3),
            }
        )

    min_margin = threshold * MARGIN_RATIO
    if runner_up is not None and margin < min_margin:
        return jsonify(
            {
                "ok": True,
                "face_detected": True,
                "matched": False,
                "uncertain": True,
                "candidates": [name, runner_up[1]],
                "distance": round(float(dist), 3),
                "margin": round(float(margin), 3),
                "margin_needed": round(float(min_margin), 3),
            }
        )

    _recent_candidates.append(name)
    confirm_count = _recent_candidates.count(name)
    confirmed = confirm_count >= RECOGNITION_CONFIRM_COUNT

    logged = False
    if confirmed:
        logged = db.log_attendance(person_id, dedupe_minutes=DEDUPE_MINUTES)

    return jsonify(
        {
            "ok": True,
            "face_detected": True,
            "matched": confirmed,
            "pending": not confirmed,
            "name": name,
            "confirm_count": confirm_count,
            "confirm_needed": RECOGNITION_CONFIRM_COUNT,
            "distance": round(float(dist), 3),
            "logged": logged,
        }
    )


def run_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    debug: bool = False,
) -> None:
    """Initialize database/models and start the VisionAttend Flask server."""
    db.init_db()
    if not models_ready():
        print("MediaPipe face models not found locally - downloading...")
        download_models()

    print(f"\n  {APP_NAME} - {APP_TAGLINE} (Author: {APP_AUTHOR})")
    print(f"  Running on http://{host}:{port}\n")
    app.run(host=host, port=port, debug=debug, use_reloader=False)


if __name__ == "__main__":
    run_server()
