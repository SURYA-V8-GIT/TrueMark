"""
Automated unit and Flask API integration tests for VisionAttend.

Uses isolated temporary SQLite databases and export directories so
`data/visionattend.db` and `data/attendance/` are never modified.
"""

import base64
from datetime import datetime, timedelta
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src import config as app_config
from src import database as db
from src import web_app
from src.face_detector import assess_frame_quality
from src.face_embedder import EmbeddingCache, distance_to_confidence, l2_normalize
from src.liveness import LivenessVerifier, compute_eye_aspect_ratio, extract_ears_from_landmarks


def _make_jpeg_data_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _make_textured_face(size: int = 160, brightness: int = 130) -> np.ndarray:
    """Generate a high-contrast synthetic BGR face-like crop that passes Laplacian sharpness."""
    rng = np.random.default_rng(42)
    base = np.full((size, size, 3), brightness, dtype=np.uint8)
    noise = rng.integers(-35, 36, size=(size, size, 1), dtype=np.int16)
    img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.circle(img, (size // 3, size // 3), 10, (30, 30, 30), -1)
    cv2.circle(img, (2 * size // 3, size // 3), 10, (30, 30, 30), -1)
    cv2.rectangle(img, (size // 3, 2 * size // 3), (2 * size // 3, 2 * size // 3 + 10), (40, 40, 40), -1)
    return img


def _make_landmarks_478(ear_target: float = 0.30) -> list[tuple[float, float]]:
    """Create 478 normalized (x, y) coordinates with controlled eye vertical opening."""
    pts = [(0.5, 0.5)] * 478
    # Horizontal eye width = 0.10 in normalized units; set vertical gap = 0.10 * ear_target
    gap = 0.10 * ear_target
    # Left eye: (33, 160, 158, 133, 153, 144)
    pts[33] = (0.30, 0.40)
    pts[133] = (0.40, 0.40)
    pts[160] = (0.33, 0.40 - gap / 2.0)
    pts[144] = (0.33, 0.40 + gap / 2.0)
    pts[158] = (0.37, 0.40 - gap / 2.0)
    pts[153] = (0.37, 0.40 + gap / 2.0)
    # Right eye: (362, 385, 387, 263, 373, 380)
    pts[362] = (0.60, 0.40)
    pts[263] = (0.70, 0.40)
    pts[385] = (0.63, 0.40 - gap / 2.0)
    pts[380] = (0.63, 0.40 + gap / 2.0)
    pts[387] = (0.67, 0.40 - gap / 2.0)
    pts[373] = (0.67, 0.40 + gap / 2.0)
    return pts


class IsolatedVisionAttendTestCase(unittest.TestCase):
    """Base test case redirecting SQLite and CSV exports to an isolated temp directory."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

        self._orig_db_path = db.DB_PATH
        self._orig_att_dir = db.ATTENDANCE_DIR
        self._orig_cfg_att_dir = app_config.ATTENDANCE_DIR
        self._orig_def_csv = db.DEFAULT_EXPORT_CSV

        db.DB_PATH = self.tmp_path / "test_visionattend.db"
        test_att_dir = self.tmp_path / "attendance"
        test_att_dir.mkdir(parents=True, exist_ok=True)
        db.ATTENDANCE_DIR = test_att_dir
        app_config.ATTENDANCE_DIR = test_att_dir
        db.DEFAULT_EXPORT_CSV = test_att_dir / "visionattend_attendance.csv"

        web_app._embedding_cache.invalidate()
        web_app._liveness.clear_session()
        db.init_db()
        self.client = web_app.app.test_client()

    def tearDown(self) -> None:
        db.DB_PATH = self._orig_db_path
        db.ATTENDANCE_DIR = self._orig_att_dir
        app_config.ATTENDANCE_DIR = self._orig_cfg_att_dir
        db.DEFAULT_EXPORT_CSV = self._orig_def_csv
        web_app._embedding_cache.invalidate()
        web_app._liveness.clear_session()
        self._tmp.cleanup()


class TestDatabaseMigrationsAndSettings(IsolatedVisionAttendTestCase):
    def test_additive_migration_preserves_legacy_records(self):
        legacy_db = self.tmp_path / "legacy.db"
        conn = sqlite3.connect(legacy_db)
        conn.executescript(
            """
            CREATE TABLE people (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                vector BLOB NOT NULL,
                dim INTEGER NOT NULL,
                pose_label TEXT
            );
            CREATE TABLE attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL
            );
            """
        )
        vec = np.ones(512, dtype=np.float32)
        conn.execute(
            "INSERT INTO people (id, name, created_at) VALUES (1, 'LegacyUser', '2026-11-28T10:00:00')"
        )
        conn.execute(
            "INSERT INTO embeddings (person_id, vector, dim, pose_label) VALUES (1, ?, 512, 'straight')",
            (vec.tobytes(),),
        )
        conn.execute(
            "INSERT INTO attendance (person_id, timestamp) VALUES (1, '2026-11-28T09:20:00')"
        )
        conn.commit()
        conn.close()

        db.DB_PATH = legacy_db
        db.init_db()

        verify = sqlite3.connect(legacy_db)
        people_cols = {r[1] for r in verify.execute("PRAGMA table_info(people)").fetchall()}
        att_cols = {r[1] for r in verify.execute("PRAGMA table_info(attendance)").fetchall()}
        tables = {r[0] for r in verify.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

        self.assertIn("member_code", people_cols)
        self.assertIn("department", people_cols)
        self.assertIn("check_out_time", att_cols)
        self.assertIn("duration_minutes", att_cols)
        self.assertIn("status", att_cols)
        self.assertIn("confidence", att_cols)
        self.assertIn("liveness_verified", att_cols)
        self.assertIn("method", att_cols)
        self.assertIn("settings", tables)

        self.assertEqual(verify.execute("SELECT name FROM people").fetchone()[0], "LegacyUser")
        self.assertEqual(verify.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0], 1)
        att_row = verify.execute("SELECT status, method FROM attendance").fetchone()
        self.assertEqual(att_row, ("Present", "face"))
        verify.close()

    def test_settings_defaults_and_updates(self):
        defaults = db.get_settings()
        self.assertEqual(defaults["work_start_time"], "09:30")
        self.assertEqual(defaults["late_grace_minutes"], 15)
        self.assertEqual(defaults["checkout_cooldown_seconds"], 60)
        self.assertAlmostEqual(defaults["recognition_threshold"], 0.68, places=2)
        self.assertTrue(defaults["liveness_required"])

        updated = db.update_settings(
            {
                "work_start_time": "08:45",
                "late_grace_minutes": 10,
                "checkout_cooldown_seconds": 30,
                "recognition_threshold": 0.62,
                "liveness_required": False,
            }
        )
        self.assertEqual(updated["work_start_time"], "08:45")
        self.assertEqual(updated["late_grace_minutes"], 10)
        self.assertEqual(updated["checkout_cooldown_seconds"], 30)
        self.assertAlmostEqual(updated["recognition_threshold"], 0.62, places=2)
        self.assertFalse(updated["liveness_required"])


class TestAttendanceStateMachineAndAbsentees(IsolatedVisionAttendTestCase):
    def test_checkin_cooldown_checkout_and_late_status(self):
        pid_ontime = db.add_person("Alice", member_code="E01", department="AI")
        pid_late = db.add_person("Bob", member_code="E02", department="Ops")

        # 09:40 <= 09:30 + 15m -> Present
        t0 = datetime(2026, 11, 30, 9, 40, 0)
        s1 = db.process_attendance_scan(pid_ontime, confidence=94.2, liveness_verified=True, now=t0)
        self.assertEqual(s1["action"], "checked_in")
        self.assertTrue(s1["logged"])
        self.assertEqual(s1["status"], "Present")

        # Rescan 25s later (< 60s cooldown) -> already_checked_in
        s2 = db.process_attendance_scan(
            pid_ontime, confidence=95.0, liveness_verified=True, now=t0 + timedelta(seconds=25)
        )
        self.assertEqual(s2["action"], "already_checked_in")
        self.assertFalse(s2["logged"])
        self.assertGreater(s2["cooldown_remaining"], 0)

        # Rescan 90s later (>= 60s cooldown) -> checked_out
        s3 = db.process_attendance_scan(
            pid_ontime, confidence=94.8, liveness_verified=True, now=t0 + timedelta(seconds=90)
        )
        self.assertEqual(s3["action"], "checked_out")
        self.assertTrue(s3["logged"])
        self.assertAlmostEqual(s3["duration_minutes"], 1.5, places=1)

        # Rescan after checkout -> already_checked_out
        s4 = db.process_attendance_scan(
            pid_ontime, confidence=94.8, liveness_verified=True, now=t0 + timedelta(seconds=150)
        )
        self.assertEqual(s4["action"], "already_checked_out")
        self.assertFalse(s4["logged"])

        # Bob arrives at 09:50 (> 09:45 cutoff) -> Late
        t_late = datetime(2026, 11, 30, 9, 50, 0)
        s_late = db.process_attendance_scan(pid_late, confidence=91.0, liveness_verified=True, now=t_late)
        self.assertEqual(s_late["action"], "checked_in")
        self.assertEqual(s_late["status"], "Late")

    def test_absentee_query_and_manual_override_audit(self):
        pid_a = db.add_person("Alice", member_code="A1", department="Eng")
        pid_b = db.add_person("Bob", member_code="B2", department="Design")

        target_date = "2026-11-30"
        db.process_attendance_scan(
            pid_a, confidence=93.0, liveness_verified=True, now=datetime(2026, 11, 30, 9, 15, 0)
        )

        absent = db.get_absent_for_date(target_date)
        self.assertEqual([m["name"] for m in absent], ["Bob"])

        rec = db.record_manual_attendance(person_id=pid_b, date_str=target_date, status="Excused")
        self.assertIsNotNone(rec)
        self.assertEqual(rec["method"], "manual")
        self.assertEqual(rec["status"], "Excused")

        self.assertEqual(db.get_absent_for_date(target_date), [])
        logs = db.get_attendance_for_date(target_date)
        by_name = {row["name"]: row for row in logs}
        self.assertEqual(by_name["Alice"]["method"], "face")
        self.assertEqual(by_name["Bob"]["method"], "manual")
        self.assertEqual(by_name["Bob"]["status"], "Excused")


class TestLivenessAndEmbeddingCache(unittest.TestCase):
    def test_ear_formula_and_blink_state_transitions(self):
        open_pts = [(0.0, 0.0), (1.0, 1.5), (2.0, 1.5), (4.0, 0.0), (2.0, -1.5), (1.0, -1.5)]
        closed_pts = [(0.0, 0.0), (1.0, 0.2), (2.0, 0.2), (4.0, 0.0), (2.0, -0.2), (1.0, -0.2)]
        self.assertGreater(compute_eye_aspect_ratio(open_pts), 0.30)
        self.assertLess(compute_eye_aspect_ratio(closed_pts), 0.15)

        lm_open = _make_landmarks_478(0.42)
        avg_ear, _, _ = extract_ears_from_landmarks(lm_open, 640, 480)
        self.assertGreater(avg_ear, 0.25)

        lm_closed = _make_landmarks_478(0.18)
        closed_ear, _, _ = extract_ears_from_landmarks(lm_closed, 640, 480)
        self.assertLess(closed_ear, 0.21)

        verifier = LivenessVerifier()
        sid = "test-session"
        tid = verifier.match_or_create_track(sid, (100, 100, 300, 300), 800.0, now=1.0)

        # Open -> 2 closed frames -> open recovery => valid blink!
        s1 = verifier.update(sid, tid, ear=0.30, yaw=0.0, pitch=0.0, now=1.1)
        self.assertFalse(s1.liveness_verified)
        s2 = verifier.update(sid, tid, ear=0.16, yaw=0.8, pitch=0.3, now=1.2)
        self.assertFalse(s2.liveness_verified)
        s3 = verifier.update(sid, tid, ear=0.17, yaw=1.1, pitch=-0.2, now=1.3)
        self.assertFalse(s3.liveness_verified)
        s4 = verifier.update(sid, tid, ear=0.29, yaw=1.4, pitch=0.5, now=1.4)
        self.assertTrue(s4.blink_detected)
        self.assertTrue(s4.liveness_verified)
        self.assertEqual(s4.status, "verified")

        # Prolonged eye closure (> 4 frames) should NOT count as a valid blink
        tid_long = verifier.match_or_create_track("long-close", (10, 10, 90, 90), 800.0, now=1.5)
        for i in range(6):
            verifier.update("long-close", tid_long, ear=0.15, yaw=float(i), pitch=0.0, now=1.6 + i * 0.1)
        s_long = verifier.update("long-close", tid_long, ear=0.30, yaw=6.5, pitch=0.2, now=2.2)
        self.assertFalse(s_long.blink_detected)
        self.assertFalse(s_long.liveness_verified)

        # Flat zero-variance static frames (8 identical frames) must fail verification
        tid_static = verifier.match_or_create_track("static-sess", (400, 100, 580, 280), 800.0, now=2.0)
        for i in range(8):
            st = verifier.update("static-sess", tid_static, ear=0.29, yaw=2.0, pitch=-1.0, now=2.1 + i * 0.1)
        self.assertTrue(st.is_static)
        self.assertFalse(st.liveness_verified)

    def test_embedding_cache_centroid_margin_and_confidence(self):
        cache = EmbeddingCache()
        v1_a = np.zeros(512, dtype=np.float32)
        v1_a[0] = 1.0
        v1_b = np.zeros(512, dtype=np.float32)
        v1_b[0] = 0.95
        v1_b[1] = 0.312

        v2 = np.zeros(512, dtype=np.float32)
        v2[10] = 1.0

        cache.build_from_records(
            [
                (1, "Surya", "S01", "AI", v1_a),
                (1, "Surya", "S01", "AI", v1_b),
                (2, "Vamsi", "V02", "ML", v2),
            ],
            epoch=1,
        )

        # Query close to Surya's centroid
        q = l2_normalize((v1_a + v1_b) / 2.0)
        res = cache.match(q, threshold=0.68, margin_ratio=0.15)
        self.assertTrue(res["matched"])
        self.assertEqual(res["name"], "Surya")
        self.assertGreaterEqual(res["confidence_pct"], 95.0)

        # Lookalike collision within margin_ratio -> uncertain
        near_tie = l2_normalize(v1_a * 0.71 + v2 * 0.70)
        tie_res = cache.match(near_tie, threshold=0.68, margin_ratio=0.15)
        self.assertFalse(tie_res["matched"])
        self.assertTrue(tie_res["uncertain"])
        self.assertEqual(set(tie_res["candidates"]), {"Surya", "Vamsi"})

        # Confidence helper strictly monotonic
        self.assertGreater(distance_to_confidence(0.15, 0.68), distance_to_confidence(0.55, 0.68))

    def test_cache_epoch_auto_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig_db = db.DB_PATH
            db.DB_PATH = Path(tmp) / "epoch.db"
            try:
                db.init_db()
                cache = EmbeddingCache()
                pid = db.add_person("First")
                v1 = np.zeros(512, dtype=np.float32)
                v1[0] = 1.0
                db.add_embedding(pid, v1, "straight")

                loaded = cache.get_or_load(db.get_all_embeddings_with_meta, db.get_cache_epoch())
                self.assertEqual(len(loaded), 1)

                # Adding a second person bumps epoch -> next get_or_load reloads automatically
                pid2 = db.add_person("Second")
                v2 = np.zeros(512, dtype=np.float32)
                v2[1] = 1.0
                db.add_embedding(pid2, v2, "straight")
                reloaded = cache.get_or_load(db.get_all_embeddings_with_meta, db.get_cache_epoch())
                self.assertEqual(len(reloaded), 2)
            finally:
                db.DB_PATH = orig_db


class TestFlaskPagesAndAPIs(IsolatedVisionAttendTestCase):
    def test_pages_health_settings_and_exports(self):
        for route in ("/", "/enroll", "/recognize"):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200)

        health = self.client.get("/api/health").get_json()
        self.assertTrue(health["ok"])
        self.assertIn("ready", health)
        self.assertIn("models_loaded", health)

        # Settings round-trip + invalid rejection
        bad = self.client.put("/api/settings", json={"work_start_time": "invalid"})
        self.assertEqual(bad.status_code, 400)

        good = self.client.put(
            "/api/settings",
            json={"checkout_cooldown_seconds": 45, "liveness_required": False},
        )
        self.assertEqual(good.status_code, 200)
        self.assertFalse(good.get_json()["settings"]["liveness_required"])

    def test_quality_gate_enrollment_and_multiface_recognize(self):
        # Verify OpenCV quality gate rejects blurry & dark crops
        frame = np.full((480, 640, 3), 130, dtype=np.uint8)
        blurry_crop = np.full((160, 160, 3), 130, dtype=np.uint8)
        q_blur = assess_frame_quality(frame, blurry_crop, raw_bbox=(200, 140, 360, 300))
        self.assertFalse(q_blur["passed"])
        self.assertIn("blurry", q_blur["hints"][0].lower())

        dark_crop = _make_textured_face(160, brightness=20)
        q_dark = assess_frame_quality(frame, dark_crop, raw_bbox=(200, 140, 360, 300))
        self.assertFalse(q_dark["passed"])
        self.assertTrue(any("dark" in h.lower() for h in q_dark["hints"]))

        # Mock detector, pose estimator, and ArcFace embedder for fast deterministic API tests
        emb_surya = np.zeros(512, dtype=np.float32)
        emb_surya[0] = 1.0
        emb_vamsi = np.zeros(512, dtype=np.float32)
        emb_vamsi[5] = 1.0

        sharp_crop = _make_textured_face(180, brightness=135)
        scene = np.full((480, 640, 3), 130, dtype=np.uint8)
        snap_url = _make_jpeg_data_url(scene)

        class FakeDetector:
            def detect_all(self, img, margin=0.25, max_faces=5):
                return [
                    {
                        "crop": sharp_crop,
                        "bbox": (80, 100, 260, 280),
                        "raw_bbox": (100, 120, 240, 260),
                        "score": 0.99,
                    }
                ][:max_faces]

        class FakePose:
            def __init__(self):
                self.ear = 0.30
                self.yaw = 0.0

            def analyze_all(self, img):
                return [
                    {
                        "pose": (self.yaw, 1.0, 0.0),
                        "yaw": self.yaw,
                        "pitch": 1.0,
                        "roll": 0.0,
                        "ear": self.ear,
                        "left_ear": self.ear,
                        "right_ear": self.ear,
                        "center": (170.0, 190.0),
                        "bbox": (100, 120, 240, 260),
                    }
                ]

        fake_det = FakeDetector()
        fake_pose = FakePose()

        with (
            patch.object(web_app, "_get_detector", return_value=fake_det),
            patch.object(web_app, "_get_pose_estimator", return_value=fake_pose),
            patch.object(web_app, "get_embedding", return_value=emb_surya),
        ):
            # Real-time quality endpoint
            q_resp = self.client.post("/api/enroll/quality", json={"image": snap_url}).get_json()
            self.assertTrue(q_resp["ok"])
            self.assertTrue(q_resp["face_detected"])
            self.assertTrue(q_resp["quality"]["passed"])

            # Enroll Surya via API
            res_enroll = self.client.post(
                "/api/enroll/capture",
                json={
                    "name": "Surya",
                    "member_code": "VA-001",
                    "department": "AI",
                    "pose_label": "straight",
                    "image": snap_url,
                },
            ).get_json()
            self.assertTrue(res_enroll["ok"])
            self.assertEqual(res_enroll["embedding_count"], 1)

            # Also add Vamsi directly to test multi-face & absent API
            pid_v = db.add_person("Vamsi", member_code="VA-002", department="Systems")
            db.add_embedding(pid_v, emb_vamsi, "straight")

            # Strict Anti-Spoof ON: 4 confirming frames without a blink -> blink_required
            self.client.put("/api/settings", json={"liveness_required": True})
            for i in range(4):
                fake_pose.yaw = float(i) * 0.5
                r = self.client.post(
                    "/api/recognize/frame",
                    json={"image": snap_url, "session_id": "s1"},
                ).get_json()
            self.assertTrue(r["face_detected"])
            self.assertEqual(r["faces"][0]["state"], "blink_required")
            self.assertEqual(r["liveness_status"], "blink_required")
            self.assertFalse(r["logged"])

            # Now execute a real blink: EAR drops < 0.21 then recovers > 0.25 -> checked_in!
            fake_pose.ear = 0.16
            self.client.post("/api/recognize/frame", json={"image": snap_url, "session_id": "s1"})
            fake_pose.ear = 0.29
            r_ok = self.client.post(
                "/api/recognize/frame",
                json={"image": snap_url, "session_id": "s1"},
            ).get_json()
            self.assertTrue(r_ok["matched"])
            self.assertTrue(r_ok["logged"])
            self.assertEqual(r_ok["action"], "checked_in")
            self.assertTrue(r_ok["liveness_verified"])

        # Multi-face frame test in Fast Kiosk Mode (Surya + Unknown face simultaneously)
        emb_unknown = np.zeros(512, dtype=np.float32)
        emb_unknown[99] = 1.0

        class MultiFaceDetector:
            def detect_all(self, img, margin=0.25, max_faces=5):
                return [
                    {
                        "crop": sharp_crop,
                        "bbox": (40, 80, 200, 240),
                        "raw_bbox": (60, 100, 180, 220),
                        "score": 0.99,
                    },
                    {
                        "crop": sharp_crop,
                        "bbox": (360, 80, 520, 240),
                        "raw_bbox": (380, 100, 500, 220),
                        "score": 0.98,
                    },
                ][:max_faces]

        class MultiPose:
            def analyze_all(self, img):
                return [
                    {
                        "pose": (0.2, 1.0, 0.0),
                        "yaw": 0.2,
                        "pitch": 1.0,
                        "roll": 0.0,
                        "ear": 0.29,
                        "left_ear": 0.29,
                        "right_ear": 0.29,
                        "center": (120.0, 160.0),
                        "bbox": (60, 100, 180, 220),
                    },
                    {
                        "pose": (-1.0, 0.5, 0.0),
                        "yaw": -1.0,
                        "pitch": 0.5,
                        "roll": 0.0,
                        "ear": 0.31,
                        "left_ear": 0.31,
                        "right_ear": 0.31,
                        "center": (440.0, 160.0),
                        "bbox": (380, 100, 500, 220),
                    },
                ]

        self.client.put("/api/settings", json={"liveness_required": False})
        with (
            patch.object(web_app, "_get_detector", return_value=MultiFaceDetector()),
            patch.object(web_app, "_get_pose_estimator", return_value=MultiPose()),
            patch.object(web_app, "get_embedding", side_effect=[emb_surya, emb_unknown] * 4),
        ):
            for _ in range(4):
                multi_resp = self.client.post(
                    "/api/recognize/frame",
                    json={"image": snap_url, "session_id": "s-multi"},
                ).get_json()
        self.assertEqual(len(multi_resp["faces"]), 2)
        self.assertEqual(multi_resp["faces"][0]["name"], "Surya")
        self.assertEqual(multi_resp["faces"][0]["state"], "already_checked_in")
        self.assertEqual(multi_resp["faces"][1]["state"], "unknown")

        # Verify summary, absent, manual override, edit/delete attendance, trends, and CSV exports
        today = datetime.now().date().isoformat()
        summary = self.client.get(f"/api/summary?date={today}").get_json()
        self.assertEqual(summary["enrolled"], 2)
        self.assertEqual(summary["present_today"], 1)
        self.assertEqual(summary["absent_today"], 1)

        absent = self.client.get(f"/api/attendance/absent?date={today}").get_json()
        self.assertEqual([a["name"] for a in absent], ["Vamsi"])

        manual = self.client.post(
            "/api/attendance/manual",
            json={"name": "Vamsi", "date": today, "status": "Present"},
        ).get_json()
        self.assertTrue(manual["ok"])
        self.assertEqual(manual["record"]["method"], "manual")

        rec_id = manual["record"]["id"]
        self.assertTrue(
            self.client.put(f"/api/attendance/{rec_id}", json={"status": "Excused"}).get_json()["ok"]
        )
        att_rows = self.client.get(f"/api/attendance?date={today}").get_json()
        vamsi_row = next(r for r in att_rows if r["id"] == rec_id)
        self.assertEqual(vamsi_row["status"], "Excused")

        trends = self.client.get(f"/api/attendance/trends?days=7&end={today}").get_json()
        self.assertEqual(len(trends), 7)
        self.assertEqual(trends[-1]["total_enrolled"], 2)

        csv_single = self.client.get(f"/api/attendance/export?date={today}")
        self.assertEqual(csv_single.status_code, 200)
        self.assertIn(b"Surya", csv_single.data)
        self.assertIn(b"Vamsi", csv_single.data)
        csv_single.close()

        csv_range = self.client.get(f"/api/attendance/export?start={today}&end={today}")
        self.assertEqual(csv_range.status_code, 200)
        self.assertIn(b"Check-In Time", csv_range.data)
        csv_range.close()

        # Verify rename/update and delete
        upd = self.client.put(
            "/api/people/Vamsi",
            json={"new_name": "Vamsi K", "department": "Research"},
        ).get_json()
        self.assertTrue(upd["ok"])
        roster = self.client.get("/api/roster").get_json()
        self.assertTrue(any(m["name"] == "Vamsi K" and m["department"] == "Research" for m in roster))

        deleted = self.client.delete("/api/people/Vamsi K").get_json()
        self.assertTrue(deleted["ok"])

        # Verify DELETE /api/attendance/<id> removes a single attendance log
        surya_rows = self.client.get(f"/api/attendance?date={today}").get_json()
        self.assertEqual(len(surya_rows), 1)
        del_att = self.client.delete(f"/api/attendance/{surya_rows[0]['id']}").get_json()
        self.assertTrue(del_att["ok"])
        self.assertEqual(self.client.get(f"/api/attendance?date={today}").get_json(), [])


if __name__ == "__main__":
    unittest.main()
