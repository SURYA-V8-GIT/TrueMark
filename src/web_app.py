"""
TrueMark Flask web server and REST API.

Pages:
    GET /                     -> Live attendance analytics dashboard
    GET /enroll               -> Student enrollment & roster management
    GET /recognize            -> Privacy-first multi-face live HUD & anti-spoofing

API Endpoints:
    GET    /api/health                -> Health, startup warm-up & model readiness
    GET    /api/summary               -> Branch-filtered daily KPIs & branch breakdown
    GET    /api/attendance            -> ?date=...&branch=... arrival log
    GET    /api/attendance/absent     -> ?date=...&branch=... absent students
    POST   /api/attendance/manual     -> Manual Present/Excused/Late admin override
    PUT    /api/attendance/<id>       -> Update attendance status
    DELETE /api/attendance/<id>       -> Delete attendance record
    GET    /api/attendance/trends     -> ?days=7&branch=... daily breakdown
    GET    /api/attendance/export     -> CSV export (?date=... or ?start=...&end=...&branch=...)
    GET    /api/settings              -> Read persisted settings
    PUT    /api/settings              -> Update persisted settings
    GET    /api/roster                -> ?branch=... enrolled students with 30d stats
    PUT    /api/roster/<person_id>    -> Edit student Name, Roll No, Branch
    POST   /api/enroll/quality        -> Real-time sharpness/lighting/pose feedback
    POST   /api/enroll/capture        -> Student registration + embedding capture
    PUT    /api/people/<name>         -> Update member name, roll_no, or branch
    DELETE /api/people/<name>         -> Delete member, embeddings, and logs
    POST   /api/recognize/frame       -> Privacy-safe multi-face recognition & liveness
"""

import base64
import binascii
import math
import threading
import time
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
    DEFAULT_HOST,
    DEFAULT_PORT,
    MARGIN_RATIO,
    MAX_FACES_PER_FRAME,
    MIN_RUNNER_UP_MARGIN,
    RECOGNITION_CONFIRM_COUNT,
    STATIC_DIR,
    TEMPLATES_DIR,
    VALID_BRANCHES,
    VERIFIED_REEMBED_COOLDOWN_SECONDS,
)
from .face_detector import (
    FaceDetector,
    HeadPoseEstimator,
    align_face_crop,
    assess_frame_quality,
    assess_recognition_quality,
    match_landmarks_to_bbox,
)
from .face_embedder import EmbeddingCache, get_embedding
from .liveness import LivenessVerifier
from .model_loader import download_models, models_ready, warm_up_arcface
from .spoof_detector import MobileScreenSpoofDetector

app = Flask(
    __name__,
    template_folder=str(TEMPLATES_DIR),
    static_folder=str(STATIC_DIR),
)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 86400


@app.after_request
def apply_cache_headers(response):
    """Cache static assets locally while keeping API telemetry uncached."""
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    elif request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "public, max-age=86400"
    return response

_detector: Optional[FaceDetector] = None
_pose_estimator: Optional[HeadPoseEstimator] = None
_detector_lock = threading.RLock()

_embedding_cache = EmbeddingCache()
_liveness = LivenessVerifier()
_spoof_detector = MobileScreenSpoofDetector()

def _clear_runtime_trackers() -> None:
    _liveness.clear_session()
    _spoof_detector.clear_session()

_engine_lock = threading.RLock()
_engine_state = {
    "ready": False,
    "warming_up": False,
    "face_detector": False,
    "face_landmarker": False,
    "arcface": False,
    "error": None,
}


def _static_asset_version() -> str:
    """Compute a lightweight version token from static file mtimes for cache-busting."""
    try:
        mtimes = [
            p.stat().st_mtime_ns
            for p in STATIC_DIR.rglob("*")
            if p.is_file()
        ]
        return str(max(mtimes) // 1_000_000) if mtimes else "1"
    except OSError:
        return "1"


@app.context_processor
def inject_brand_metadata():
    """Provide TrueMark branding and valid branch options to HTML templates."""
    return {
        "app_name": APP_NAME,
        "app_tagline": APP_TAGLINE,
        "app_author": APP_AUTHOR,
        "valid_branches": VALID_BRANCHES,
        "asset_version": _static_asset_version(),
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
        warm_up_arcface()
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

    thread = threading.Thread(target=_run_warmup, name="truemark-warmup", daemon=True)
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
    branch = request.args.get("branch")
    return jsonify(db.get_summary_stats(date_str=date_str, branch=branch))


@app.route("/api/attendance")
def api_attendance():
    date_str = request.args.get("date") or datetime.now().date().isoformat()
    branch = request.args.get("branch")
    return jsonify(db.get_attendance_for_date(date_str, branch=branch))


@app.route("/api/attendance/absent")
def api_attendance_absent():
    date_str = request.args.get("date") or datetime.now().date().isoformat()
    branch = request.args.get("branch")
    return jsonify(db.get_absent_for_date(date_str, branch=branch))


@app.route("/api/attendance/manual", methods=["POST"])
def api_attendance_manual():
    payload = request.get_json(silent=True) or {}
    person_id = payload.get("person_id")
    name = payload.get("name")
    date_str = payload.get("date") or datetime.now().date().isoformat()
    status = (payload.get("status") or "Present").strip()
    override_reason = (
        payload.get("override_reason")
        if payload.get("override_reason") is not None
        else payload.get("reason")
    ) or ""

    if person_id is None and not (name or "").strip():
        return jsonify({"ok": False, "error": "person_id or name is required."}), 400

    try:
        record = db.record_manual_attendance(
            person_id=person_id,
            name=name,
            date_str=date_str,
            status=status,
            override_reason=str(override_reason),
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
    override_reason = (
        payload.get("override_reason")
        if payload.get("override_reason") is not None
        else payload.get("reason")
    )
    try:
        updated = db.update_attendance_record(
            record_id,
            status,
            override_reason=str(override_reason) if override_reason is not None else "",
        )
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    if not updated:
        return jsonify({"ok": False, "error": "Attendance record not found."}), 404
    return jsonify({"ok": True, "record": updated})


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
    branch = request.args.get("branch")
    return jsonify(db.get_attendance_trends(days=days, end_date=end_date, branch=branch))


@app.route("/api/attendance/export")
def api_attendance_export():
    start_date = request.args.get("start")
    end_date = request.args.get("end")
    date_str = request.args.get("date") or datetime.now().date().isoformat()
    branch = request.args.get("branch")
    fmt = (request.args.get("format") or "csv").strip().lower()

    export_fn = db.export_attendance_xlsx if fmt == "xlsx" else db.export_attendance_csv
    if start_date and end_date:
        out_path, _count = export_fn(
            start_date=start_date, end_date=end_date, branch=branch
        )
    else:
        out_path, _count = export_fn(date_str=date_str, branch=branch)

    mimetype = (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        if fmt == "xlsx"
        else "text/csv; charset=utf-8"
    )
    return send_file(
        out_path,
        mimetype=mimetype,
        as_attachment=True,
        download_name=out_path.name,
    )


@app.route("/api/spoof-logs", methods=["GET"])
def api_get_spoof_logs():
    date_str = request.args.get("date") or datetime.now().date().isoformat()
    return jsonify(db.get_spoof_logs(date_str))


@app.route("/api/spoof-logs", methods=["DELETE"])
def api_delete_spoof_logs():
    date_str = request.args.get("date") or datetime.now().date().isoformat()
    deleted = db.clear_spoof_logs(date_str)
    return jsonify({"ok": True, "date": date_str, "deleted": deleted})


@app.route("/api/roster")
def api_roster():
    branch = request.args.get("branch")
    query = request.args.get("q")
    return jsonify(db.get_roster_with_stats(branch=branch, query=query))


@app.route("/api/roster/<int:person_id>/history")
def api_roster_history(person_id: int):
    history = db.get_person_history(person_id)
    if history is None:
        return jsonify({"ok": False, "error": "Member not found."}), 404
    return jsonify({"ok": True, **history})


@app.route("/api/roster/<int:person_id>", methods=["PUT"])
def api_roster_edit(person_id: int):
    payload = request.get_json(silent=True) or {}
    name = payload.get("name") if "name" in payload else payload.get("new_name")
    roll_no = payload.get("roll_no") if "roll_no" in payload else payload.get("member_code")
    branch = payload.get("branch") if "branch" in payload else payload.get("department")

    ok, err = db.update_person_by_id(
        person_id,
        name=str(name).strip() if name is not None else None,
        roll_no=str(roll_no) if roll_no is not None else None,
        branch=str(branch) if branch is not None else None,
    )
    if not ok:
        code = 404 if err == "Member not found." else 400
        return jsonify({"ok": False, "error": err}), code

    _invalidate_embeddings_cache()
    _clear_runtime_trackers()
    return jsonify({"ok": True, "member": db.get_person_by_id(person_id)})


# ---------------------------------------------------------------------------
# Enroll / Manage API
# ---------------------------------------------------------------------------


def _analyze_enroll_frame(frame: np.ndarray) -> tuple[Optional[np.ndarray], Optional[dict]]:
    """Detect primary face, estimate head pose, align eyes, and collect quality telemetry."""
    with _detector_lock:
        faces = _get_detector().detect_all(frame, max_faces=1)
        if not faces:
            return None, None
        face = faces[0]
        landmarked = _get_pose_estimator().analyze_all(frame)

    lm = match_landmarks_to_bbox(face["bbox"], landmarked)
    pose = lm["pose"] if lm else None
    landmarks = lm.get("landmarks") if lm else None
    quality = assess_frame_quality(
        frame,
        face["crop"],
        raw_bbox=face["raw_bbox"],
        pose=pose,
    )
    aligned_crop = align_face_crop(
        frame,
        landmarks=landmarks,
        raw_bbox=face["raw_bbox"],
        fallback_crop=face["crop"],
    )
    return aligned_crop, quality


@app.route("/api/enroll/quality", methods=["POST"])
def api_enroll_quality():
    payload = request.get_json(silent=True) or {}
    frame = _decode_snapshot(payload.get("image"))
    if frame is None:
        return jsonify({"ok": False, "error": "Could not decode image snapshot."}), 400

    try:
        crop, quality = _analyze_enroll_frame(frame)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Quality analysis error: {exc}"}), 500

    if crop is None or quality is None:
        return jsonify(
            {
                "ok": True,
                "face_detected": False,
                "quality": {
                    "passed": False,
                    "hints": ["Position face inside the camera guide"],
                    "warnings": [],
                },
            }
        )
    return jsonify({"ok": True, "face_detected": True, "quality": quality})


@app.route("/api/enroll/capture", methods=["POST"])
def api_enroll_capture():
    payload = request.get_json(silent=True) or {}
    mode = (payload.get("mode") or "new").strip().lower()
    is_reimage = mode in ("existing", "reimage")
    pose_action = (payload.get("pose_action") or "append").strip().lower()
    if pose_action not in ("append", "replace"):
        return jsonify({"ok": False, "error": "pose_action must be 'append' or 'replace'."}), 400

    pose_label = (payload.get("pose_label") or "").strip()
    image = payload.get("image")

    if is_reimage:
        person_id_raw = payload.get("person_id")
        name = (payload.get("name") or "").strip()
        try:
            existing = (
                db.get_person_by_id(int(person_id_raw))
                if person_id_raw is not None
                else None
            )
        except (TypeError, ValueError):
            existing = None
        if existing is None and name:
            row = db.get_person_by_name(name)
            if row:
                existing = db.get_person_by_id(row[0])
        if existing is None:
            return jsonify({"ok": False, "error": "Selected student was not found."}), 404
        target_person_id = existing["id"]
        name = existing["name"]
        roll_no = existing["roll_no"]
        branch = existing["branch"]
    else:
        target_person_id = None
        name = (payload.get("name") or "").strip()
        raw_roll = (
            payload.get("roll_no")
            if payload.get("roll_no") is not None
            else payload.get("member_code")
        )
        raw_branch = (
            payload.get("branch")
            if payload.get("branch") is not None
            else payload.get("department")
        )
        roll_no = db.normalize_roll_no(raw_roll)
        branch = db.normalize_branch(raw_branch)

        if not name:
            return jsonify({"ok": False, "error": "Student Name is required."}), 400
        if not roll_no:
            return jsonify({"ok": False, "error": "Roll No is required."}), 400
        if branch not in VALID_BRANCHES:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": f"Select a valid Branch ({', '.join(VALID_BRANCHES)}).",
                    }
                ),
                400,
            )

    frame = _decode_snapshot(image)
    if frame is None:
        return jsonify({"ok": False, "error": "Could not decode image snapshot."}), 400

    try:
        crop, quality = _analyze_enroll_frame(frame)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Face detection error: {exc}"}), 500

    if crop is None or crop.size == 0 or quality is None:
        return jsonify(
            {
                "ok": False,
                "error": "No face detected — center your face in frame and try again.",
                "quality": {"passed": False, "hints": ["No face detected"], "warnings": []},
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

    try:
        embedding = get_embedding(crop)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Embedding extraction error: {exc}"}), 500

    if is_reimage and target_person_id is not None:
        person_id = target_person_id
        if pose_action == "replace":
            db.replace_person_embeddings(person_id, embedding, pose_label=pose_label)
        else:
            db.add_embedding(person_id, embedding, pose_label=pose_label)
    else:
        try:
            person_id = db.add_person(
                name,
                roll_no=roll_no,
                branch=branch,
                require_student_fields=True,
            )
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        db.add_embedding(person_id, embedding, pose_label=pose_label)

    _invalidate_embeddings_cache()
    _clear_runtime_trackers()

    embedding_count = db.count_person_embeddings(person_id)
    return jsonify(
        {
            "ok": True,
            "person_id": person_id,
            "name": name,
            "roll_no": roll_no,
            "branch": branch,
            "pose_action": pose_action,
            "embedding_count": embedding_count,
            "quality": quality,
        }
    )


@app.route("/api/people/<path:name>", methods=["PUT"])
def api_rename_person(name):
    payload = request.get_json(silent=True) or {}
    new_name = payload.get("new_name") if "new_name" in payload else payload.get("name")
    roll_no = payload.get("roll_no") if "roll_no" in payload else payload.get("member_code")
    branch = payload.get("branch") if "branch" in payload else payload.get("department")

    if new_name is not None and not str(new_name).strip():
        return jsonify({"ok": False, "error": "New name cannot be empty."}), 400

    ok, err = db.update_person(
        name,
        new_name=str(new_name).strip() if new_name is not None else None,
        roll_no=str(roll_no) if roll_no is not None else None,
        branch=str(branch) if branch is not None else None,
    )
    if not ok:
        return jsonify({"ok": False, "error": err or "Could not update member."}), 400

    _invalidate_embeddings_cache()
    _clear_runtime_trackers()
    return jsonify({"ok": True})


@app.route("/api/people/<path:name>", methods=["DELETE"])
def api_delete_person(name):
    ok = db.delete_person(name)
    _invalidate_embeddings_cache()
    _clear_runtime_trackers()
    return jsonify({"ok": ok})


# ---------------------------------------------------------------------------
# Privacy-First Multi-Face Recognize API
# ---------------------------------------------------------------------------


def _build_unverified_face(
    track_id: int,
    bbox: list[int],
    state: str,
    display_label: str,
    live,
    spoof: Optional[dict] = None,
    quality: Optional[dict] = None,
) -> dict:
    """
    Build a strictly neutral pre-verification face payload with ZERO identity
    fields (`name`, `roll_no`, `branch`, or `person` are never emitted).
    """
    sp = spoof or {}
    is_spoof = state == "spoof_blocked" or bool(sp.get("is_spoof", False))
    payload = {
        "track_id": track_id,
        "bbox": bbox,
        "state": state,
        "display_label": display_label,
        "matched": False,
        "logged": False,
        "liveness_status": "spoof_blocked" if is_spoof else live.status,
        "liveness_verified": False if is_spoof else live.liveness_verified,
        "challenge": live.challenge_type,
        "is_static": live.is_static,
        "ear": live.ear,
        "spoof_blocked": is_spoof,
        "spoof_borderline": bool(sp.get("borderline", False)),
        "spoof_score": float(sp.get("spoof_score", 0.0)),
        "spoof_triggers": list(sp.get("triggers", [])),
        "spoof_signals": dict(sp.get("signals", {})),
    }
    if quality is not None:
        payload["quality_ok"] = bool(quality.get("passed", True))
        if quality.get("reason"):
            payload["quality_reason"] = quality["reason"]
    return payload


def _build_verified_face(
    track_id: int,
    bbox: list[int],
    person_id: int,
    person_meta: dict,
    scan: dict,
    liveness_verified: bool,
    is_static: bool,
    ear: Optional[float],
    liveness_required: bool,
    spoof: Optional[dict] = None,
    challenge: str = "blink",
) -> dict:
    """Build a finalized face payload after both identity and liveness are confirmed."""
    state = scan["state"]
    if state == "marked":
        display_label = "Attendance Marked ✓"
    elif state == "checked_out":
        display_label = "Checked Out ✓"
    else:
        display_label = f"Already Marked ({scan['marked_time']})"

    sp = spoof or {}
    person_payload = {
        "id": person_id,
        "name": person_meta["name"],
        "roll_no": person_meta.get("roll_no", ""),
        "branch": person_meta.get("branch", ""),
        "status": scan["status"],
        "marked_at": scan["marked_at"],
        "marked_time": scan["marked_time"],
        "confidence_pct": person_meta["confidence_pct"],
        "liveness_verified": liveness_verified,
    }

    return {
        "track_id": track_id,
        "bbox": bbox,
        "state": state,
        "display_label": display_label,
        "matched": True,
        "logged": bool(scan["logged"]),
        "action": scan["action"],
        "status": scan["status"],
        "person": person_payload,
        "liveness_status": (
            "verified"
            if liveness_verified
            else ("kiosk_mode" if not liveness_required else "verified")
        ),
        "liveness_verified": liveness_verified,
        "challenge": challenge,
        "is_static": is_static,
        "ear": ear,
        "spoof_blocked": False,
        "spoof_borderline": bool(sp.get("borderline", False)),
        "spoof_score": float(sp.get("spoof_score", 0.0)),
        "spoof_triggers": list(sp.get("triggers", [])),
        "spoof_signals": dict(sp.get("signals", {})),
    }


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
    checkout_enabled = bool(settings["checkout_enabled"])
    threshold = float(settings["recognition_threshold"])
    spoof_shield_enabled = bool(settings.get("spoof_shield_enabled", True))
    spoof_sensitivity = str(settings.get("spoof_sensitivity", "balanced"))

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
                "spoof_shield_enabled": spoof_shield_enabled,
                "spoof_sensitivity": spoof_sensitivity,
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
                "spoof_shield_enabled": spoof_shield_enabled,
                "spoof_sensitivity": spoof_sensitivity,
                "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            }
        )

    faces_out = []
    num_faces = len(detected)

    for face in detected:
        bbox = face["bbox"]
        raw_bbox = face.get("raw_bbox")
        bbox_list = list(bbox)
        crop = face["crop"]
        lm = match_landmarks_to_bbox(bbox, landmarked)
        ear = lm["ear"] if lm else None
        yaw = lm["yaw"] if lm else None
        pitch = lm["pitch"] if lm else None
        landmarks = lm.get("landmarks") if lm else None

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

        # Always run Passive Mobile Screen Shield BEFORE recognition / attendance logging
        if spoof_shield_enabled:
            spoof_res = _spoof_detector.evaluate(
                frame,
                bbox=bbox,
                raw_bbox=raw_bbox,
                landmarks=landmarks,
                session_id=session_id,
                track_id=track_id,
                sensitivity=spoof_sensitivity,
            )
        else:
            spoof_res = {
                "is_spoof": False,
                "borderline": False,
                "spoof_score": 0.0,
                "raw_score": 0.0,
                "triggers": [],
                "signals": {"bezel": 0.0, "moire": 0.0, "color_glare": 0.0, "flatness": 0.0},
            }

        if spoof_res["is_spoof"]:
            _liveness.invalidate_track_verification(session_id, track_id)
            if _liveness.should_log_spoof(session_id, track_id):
                db.log_spoof_attempt(
                    spoof_score=spoof_res["spoof_score"],
                    triggers=spoof_res["triggers"],
                    sensitivity=spoof_sensitivity,
                    mode="strict" if liveness_required else "kiosk",
                )
            faces_out.append(
                _build_unverified_face(
                    track_id=track_id,
                    bbox=bbox_list,
                    state="spoof_blocked",
                    display_label="Spoof Blocked — Mobile Screen / Photo Detected",
                    live=live,
                    spoof=spoof_res,
                )
            )
            continue

        needs_liveness_gate = liveness_required or bool(spoof_res["borderline"])

        # Skip redundant ArcFace inference for a recently verified track still in cooldown
        recent = _liveness.get_recent_verification(session_id, track_id, bbox)
        cooldown_blocks_checkout = (
            recent is not None
            and (
                not checkout_enabled
                or recent["scan"].get("state") == "checked_out"
                or recent["scan"].get("action") == "already_checked_out"
                or recent["scan"].get("cooldown_remaining", 0) > VERIFIED_REEMBED_COOLDOWN_SECONDS
            )
        )
        if (
            cooldown_blocks_checkout
            and not spoof_res["is_spoof"]
            and not (needs_liveness_gate and not live.liveness_verified)
        ):
            scan = db.process_attendance_scan(
                person_id=recent["person_id"],
                confidence=recent["person_meta"]["confidence_pct"],
                liveness_verified=live.liveness_verified,
                method="face",
            )
            faces_out.append(
                _build_verified_face(
                    track_id=track_id,
                    bbox=bbox_list,
                    person_id=recent["person_id"],
                    person_meta=recent["person_meta"],
                    scan=scan,
                    liveness_verified=live.liveness_verified,
                    is_static=live.is_static,
                    ear=live.ear,
                    liveness_required=liveness_required,
                    spoof=spoof_res,
                    challenge=live.challenge_type,
                )
            )
            continue

        # Never run ArcFace while active liveness challenge is still pending
        if needs_liveness_gate and not live.liveness_verified:
            faces_out.append(
                _build_unverified_face(
                    track_id=track_id,
                    bbox=bbox_list,
                    state="blink_required",
                    display_label=live.challenge_prompt,
                    live=live,
                    spoof=spoof_res,
                )
            )
            continue

        # Pre-recognition quality gate: reject tiny/blurry/badly-lit/extreme-pose frames
        rq = assess_recognition_quality(
            frame,
            crop,
            raw_bbox=raw_bbox,
            pose=lm["pose"] if lm else None,
        )
        if not rq["passed"]:
            faces_out.append(
                _build_unverified_face(
                    track_id=track_id,
                    bbox=bbox_list,
                    state="scanning",
                    display_label=rq["guidance"],
                    live=live,
                    spoof=spoof_res,
                    quality=rq,
                )
            )
            continue

        aligned_crop = align_face_crop(
            frame,
            landmarks=landmarks,
            raw_bbox=raw_bbox,
            fallback_crop=crop,
        )
        embedding = get_embedding(aligned_crop)
        match = _embedding_cache.match(
            embedding,
            threshold=threshold,
            margin_ratio=MARGIN_RATIO,
            min_margin_abs=MIN_RUNNER_UP_MARGIN,
        )

        if not match.get("matched"):
            _liveness.push_candidate(session_id, track_id, None)
            if match.get("uncertain"):
                faces_out.append(
                    _build_unverified_face(
                        track_id=track_id,
                        bbox=bbox_list,
                        state="scanning",
                        display_label="Hold steady — verifying",
                        live=live,
                        spoof=spoof_res,
                        quality=rq,
                    )
                )
            else:
                faces_out.append(
                    _build_unverified_face(
                        track_id=track_id,
                        bbox=bbox_list,
                        state="unknown",
                        display_label="Unrecognized",
                        live=live,
                        spoof=spoof_res,
                        quality=rq,
                    )
                )
            continue

        person_id = match["person_id"]
        confirm_count = _liveness.push_candidate(session_id, track_id, person_id)
        if confirm_count < RECOGNITION_CONFIRM_COUNT:
            faces_out.append(
                _build_unverified_face(
                    track_id=track_id,
                    bbox=bbox_list,
                    state="scanning",
                    display_label="Scanning...",
                    live=live,
                    spoof=spoof_res,
                    quality=rq,
                )
            )
            continue

        # Hard guard: never log attendance unless passive shield & active liveness passed
        if spoof_res["is_spoof"] or (needs_liveness_gate and not live.liveness_verified):
            continue

        scan = db.process_attendance_scan(
            person_id=person_id,
            confidence=match["confidence_pct"],
            liveness_verified=live.liveness_verified,
            method="face",
        )
        if scan["action"] == "checked_out":
            _liveness.consume_blink(session_id, track_id)

        person_meta = {
            "name": match["name"],
            "roll_no": match["roll_no"],
            "branch": match["branch"],
            "confidence_pct": match["confidence_pct"],
        }
        _liveness.mark_track_verified(
            session_id=session_id,
            track_id=track_id,
            person_id=person_id,
            person_meta=person_meta,
            scan_result=scan,
            cooldown_seconds=VERIFIED_REEMBED_COOLDOWN_SECONDS,
        )

        faces_out.append(
            _build_verified_face(
                track_id=track_id,
                bbox=bbox_list,
                person_id=person_id,
                person_meta=person_meta,
                scan=scan,
                liveness_verified=live.liveness_verified,
                is_static=live.is_static,
                ear=live.ear,
                liveness_required=liveness_required,
                spoof=spoof_res,
                challenge=live.challenge_type,
            )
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
        "spoof_shield_enabled": spoof_shield_enabled,
        "spoof_sensitivity": spoof_sensitivity,
        "latency_ms": latency_ms,
        "matched": primary["matched"],
        "logged": primary["logged"],
        "state": primary["state"],
        "display_label": primary["display_label"],
        "liveness_status": primary["liveness_status"],
        "liveness_verified": primary["liveness_verified"],
        "challenge": primary.get("challenge"),
        "ear": primary["ear"],
        "spoof_blocked": primary.get("spoof_blocked", False),
        "spoof_score": primary.get("spoof_score", 0.0),
        "spoof_triggers": primary.get("spoof_triggers", []),
    }
    if primary["matched"] and not primary.get("spoof_blocked") and "person" in primary:
        response["person"] = primary["person"]
        response["action"] = primary.get("action")
        response["status"] = primary.get("status")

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
