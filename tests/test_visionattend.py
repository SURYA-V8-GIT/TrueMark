"""
Automated unit and Flask API integration tests for VisionAttend.

Uses isolated temporary SQLite databases and export directories so
`data/visionattend.db` and `data/attendance/` are never modified.
"""

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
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
from src.face_detector import assess_frame_quality, normalize_lighting_clahe
from src.face_embedder import EmbeddingCache, distance_to_confidence, l2_normalize
from src.liveness import LivenessVerifier, compute_eye_aspect_ratio, extract_ears_from_landmarks


def _make_jpeg_data_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _make_textured_face(size: int = 160, brightness: int = 130) -> np.ndarray:
    """Generate a textured synthetic BGR face-like crop."""
    rng = np.random.default_rng(42)
    base = np.full((size, size, 3), brightness, dtype=np.uint8)
    noise = rng.integers(-35, 36, size=(size, size, 1), dtype=np.int16)
    img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.circle(img, (size // 3, size // 3), 10, (30, 30, 30), -1)
    cv2.circle(img, (2 * size // 3, size // 3), 10, (30, 30, 30), -1)
    cv2.rectangle(img, (size // 3, 2 * size // 3), (2 * size // 3, 2 * size // 3 + 10), (40, 40, 40), -1)
    return img


def _make_landmarks_478(ear_target: float = 0.42) -> list[tuple[float, float]]:
    """Create 478 normalized (x, y) coordinates with controlled eye vertical opening."""
    pts = [(0.5, 0.5)] * 478
    gap = 0.10 * ear_target
    pts[33] = (0.30, 0.40)
    pts[133] = (0.40, 0.40)
    pts[160] = (0.33, 0.40 - gap / 2.0)
    pts[144] = (0.33, 0.40 + gap / 2.0)
    pts[158] = (0.37, 0.40 - gap / 2.0)
    pts[153] = (0.37, 0.40 + gap / 2.0)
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


class TestDatabaseMigrationsAndUniqueLock(IsolatedVisionAttendTestCase):
    def test_additive_migration_deduplicates_and_preserves_legacy_records(self):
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
        # Deliberately insert two duplicate same-day rows to test safe deduplication
        conn.execute(
            "INSERT INTO attendance (person_id, timestamp) VALUES (1, '2026-11-28T09:40:00')"
        )
        conn.execute(
            "INSERT INTO attendance (person_id, timestamp) VALUES (1, '2026-11-28T09:15:00')"
        )
        conn.commit()
        conn.close()

        db.DB_PATH = legacy_db
        db.init_db()

        verify = sqlite3.connect(legacy_db)
        att_cols = {r[1] for r in verify.execute("PRAGMA table_info(attendance)").fetchall()}
        indexes = {r[0] for r in verify.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}

        self.assertIn("date", att_cols)
        self.assertIn("idx_attendance_unique_day", indexes)
        self.assertIn("idx_people_roll_no", indexes)

        # Kept earliest timestamp ('09:15:00') and removed duplicate
        rows = verify.execute("SELECT timestamp, date FROM attendance").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0], ("2026-11-28T09:15:00", "2026-11-28"))
        self.assertEqual(verify.execute("SELECT name FROM people").fetchone()[0], "LegacyUser")
        self.assertEqual(verify.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0], 1)
        verify.close()

    def test_concurrent_same_day_scans_never_duplicate(self):
        pid = db.add_person("Concurrent Student", roll_no="22CS099", branch="CSE")
        scan_dt = datetime(2026, 11, 30, 9, 25, 0)

        def _worker(_idx):
            return db.process_attendance_scan(
                pid, confidence=95.0, liveness_verified=True, now=scan_dt
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(10)))

        marked_count = sum(1 for r in results if r["state"] == "marked" and r["logged"])
        already_count = sum(1 for r in results if r["state"] == "already_marked" and not r["logged"])
        self.assertEqual(marked_count, 1)
        self.assertEqual(already_count, 9)

        conn = db.get_connection()
        try:
            row_count = conn.execute(
                "SELECT COUNT(*) FROM attendance WHERE person_id = ? AND date = '2026-11-30'",
                (pid,),
            ).fetchone()[0]
            self.assertEqual(row_count, 1)
        finally:
            conn.close()

    def test_once_per_day_default_and_late_status(self):
        defaults = db.get_settings()
        self.assertFalse(defaults["checkout_enabled"])

        pid_on_time = db.add_person("Alice", roll_no="22CSD01", branch="CSD")
        pid_late = db.add_person("Bob", roll_no="22CSE02", branch="CSE")

        s1 = db.process_attendance_scan(
            pid_on_time, confidence=96.0, liveness_verified=True, now=datetime(2026, 11, 30, 9, 40, 0)
        )
        self.assertEqual(s1["state"], "marked")
        self.assertEqual(s1["status"], "Present")
        self.assertTrue(s1["logged"])

        # Repeat scan even 4 hours later stays already_marked by default
        s2 = db.process_attendance_scan(
            pid_on_time, confidence=96.0, liveness_verified=True, now=datetime(2026, 11, 30, 13, 40, 0)
        )
        self.assertEqual(s2["state"], "already_marked")
        self.assertFalse(s2["logged"])
        self.assertEqual(s2["marked_time"], "09:40")

        s_late = db.process_attendance_scan(
            pid_late, confidence=91.0, liveness_verified=True, now=datetime(2026, 11, 30, 9, 55, 0)
        )
        self.assertEqual(s_late["state"], "marked")
        self.assertEqual(s_late["status"], "Late")


class TestLivenessAndVectorizedEmbeddingCache(unittest.TestCase):
    def test_snappy_ear_blink_and_static_rejection(self):
        lm_open = _make_landmarks_478(0.42)
        avg_ear, _, _ = extract_ears_from_landmarks(lm_open, 640, 480)
        self.assertGreater(avg_ear, 0.245)

        lm_closed = _make_landmarks_478(0.18)
        closed_ear, _, _ = extract_ears_from_landmarks(lm_closed, 640, 480)
        self.assertLess(closed_ear, 0.225)

        verifier = LivenessVerifier()
        sid = "snappy-blink"
        tid = verifier.match_or_create_track(sid, (100, 100, 300, 300), 800.0, now=1.0)
        verifier.update(sid, tid, ear=0.28, yaw=0.0, pitch=0.0, now=1.1)
        verifier.update(sid, tid, ear=0.21, yaw=0.5, pitch=0.2, now=1.2)
        res = verifier.update(sid, tid, ear=0.26, yaw=1.0, pitch=0.4, now=1.3)
        self.assertTrue(res.blink_detected)
        self.assertTrue(res.liveness_verified)

        # Static frames rejected
        tid_static = verifier.match_or_create_track("static-sess", (400, 100, 580, 280), 800.0, now=2.0)
        for i in range(8):
            st = verifier.update("static-sess", tid_static, ear=0.29, yaw=2.0, pitch=-1.0, now=2.1 + i * 0.1)
        self.assertTrue(st.is_static)
        self.assertFalse(st.liveness_verified)

    def test_vectorized_matrix_fast_track_and_clahe(self):
        cache = EmbeddingCache()
        v1 = np.zeros(512, dtype=np.float32)
        v1[0] = 1.0
        v2 = np.zeros(512, dtype=np.float32)
        v2[1] = 1.0

        cache.build_from_records(
            [
                (1, "Surya", "22CSD01", "CSD", v1),
                (2, "Vamsi", "22CSE02", "CSE", v2),
            ],
            epoch=1,
        )
        self.assertEqual(cache._matrix.shape, (2, 512))
        self.assertEqual(cache._centroid_matrix.shape, (2, 512))

        # Very strong match (dist ~0.0 <= 0.42) with margin ~1.0 >= 0.12 -> fast_track=True
        res_fast = cache.match(v1, threshold=0.68, margin_ratio=0.15)
        self.assertTrue(res_fast["matched"])
        self.assertTrue(res_fast["fast_track"])
        self.assertEqual(res_fast["roll_no"], "22CSD01")
        self.assertEqual(res_fast["branch"], "CSD")

        # Moderate match (dist ~0.55 > 0.42) -> matched=True, fast_track=False (requires 2 frames)
        q_mod = l2_normalize(v1 * 0.45 + np.eye(1, 512, 9, dtype=np.float32).ravel() * 0.893)
        res_mod = cache.match(q_mod, threshold=0.68, margin_ratio=0.15)
        self.assertTrue(res_mod["matched"])
        self.assertFalse(res_mod["fast_track"])

        # CLAHE preprocessing on dim and harsh crops, plus close-up face passing quality
        dim_crop = _make_textured_face(160, brightness=35)
        norm_dim, applied_dim, _ = normalize_lighting_clahe(dim_crop)
        self.assertTrue(applied_dim)
        self.assertEqual(norm_dim.shape, dim_crop.shape)

        harsh_crop = _make_textured_face(160, brightness=230)
        _norm_hi, applied_hi, _ = normalize_lighting_clahe(harsh_crop)
        self.assertTrue(applied_hi)

        # Close-up face (covers 95% of frame) MUST pass quality check
        closeup_frame = _make_textured_face(480, brightness=130)
        q_close = assess_frame_quality(closeup_frame, closeup_frame, raw_bbox=(10, 10, 470, 470))
        self.assertTrue(q_close["passed"])

        # Tiny noise (< 40px) rejected
        q_tiny = assess_frame_quality(closeup_frame, closeup_frame[:30, :30], raw_bbox=(0, 0, 30, 30))
        self.assertFalse(q_tiny["passed"])


class TestPrivacyHudRegistrationAndBranchFilters(IsolatedVisionAttendTestCase):
    def test_registration_validation_and_roster_edit(self):
        sharp_crop = _make_textured_face(180, brightness=135)
        scene = np.full((480, 640, 3), 130, dtype=np.uint8)
        snap_url = _make_jpeg_data_url(scene)
        emb_a = np.zeros(512, dtype=np.float32)
        emb_a[0] = 1.0

        class FakeDetector:
            def detect_all(self, img, margin=0.25, max_faces=5):
                return [{"crop": sharp_crop, "bbox": (80, 100, 260, 280), "raw_bbox": (100, 120, 240, 260), "score": 0.99}]

        class FakePose:
            def analyze_all(self, img):
                return [{"pose": (0.0, 0.0, 0.0), "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "ear": 0.30, "left_ear": 0.30, "right_ear": 0.30, "center": (170.0, 190.0), "bbox": (100, 120, 240, 260)}]

        with (
            patch.object(web_app, "_get_detector", return_value=FakeDetector()),
            patch.object(web_app, "_get_pose_estimator", return_value=FakePose()),
            patch.object(web_app, "get_embedding", return_value=emb_a),
        ):
            # Missing Roll No -> 400
            r_no_roll = self.client.post(
                "/api/enroll/capture",
                json={"name": "Asha", "roll_no": "", "branch": "CSD", "image": snap_url},
            )
            self.assertEqual(r_no_roll.status_code, 400)

            # Invalid branch -> 400
            r_bad_br = self.client.post(
                "/api/enroll/capture",
                json={"name": "Asha", "roll_no": "22CSD01", "branch": "BIO", "image": snap_url},
            )
            self.assertEqual(r_bad_br.status_code, 400)

            # Valid registration (lowercase roll_no normalized to uppercase)
            r_ok = self.client.post(
                "/api/enroll/capture",
                json={"name": "Asha", "roll_no": "22csd01", "branch": "CSD", "pose_label": "straight", "image": snap_url},
            )
            self.assertEqual(r_ok.status_code, 200)
            data_ok = r_ok.get_json()
            self.assertTrue(data_ok["ok"])
            self.assertEqual(data_ok["roll_no"], "22CSD01")
            self.assertEqual(data_ok["branch"], "CSD")

            # Duplicate Roll No rejected -> 400
            r_dup = self.client.post(
                "/api/enroll/capture",
                json={"name": "Other Student", "roll_no": "22CSD01", "branch": "CSE", "image": snap_url},
            )
            self.assertEqual(r_dup.status_code, 400)

            # Register a second student & test PUT /api/roster/<person_id> edit + duplicate clash
            r_b = self.client.post(
                "/api/enroll/capture",
                json={"name": "Ravi", "roll_no": "22CSE10", "branch": "CSE", "pose_label": "straight", "image": snap_url},
            ).get_json()
            pid_b = r_b["person_id"]

            r_edit_dup = self.client.put(
                f"/api/roster/{pid_b}",
                json={"name": "Ravi Kumar", "roll_no": "22CSD01", "branch": "ECE"},
            )
            self.assertEqual(r_edit_dup.status_code, 400)

            r_edit_ok = self.client.put(
                f"/api/roster/{pid_b}",
                json={"name": "Ravi Kumar", "roll_no": "22ece99", "branch": "ECE"},
            )
            self.assertEqual(r_edit_ok.status_code, 200)
            member = r_edit_ok.get_json()["member"]
            self.assertEqual(member["name"], "Ravi Kumar")
            self.assertEqual(member["roll_no"], "22ECE99")
            self.assertEqual(member["branch"], "ECE")

    def test_zero_pre_verification_leak_and_confirmed_payload(self):
        emb_surya = np.zeros(512, dtype=np.float32)
        emb_surya[0] = 1.0
        emb_other = np.zeros(512, dtype=np.float32)
        emb_other[2] = 1.0
        emb_unknown = np.zeros(512, dtype=np.float32)
        emb_unknown[99] = 1.0

        pid_s = db.add_person("Surya Secret", roll_no="22CSD77", branch="CSD")
        db.add_embedding(pid_s, emb_surya, "straight")
        pid_o = db.add_person("Other Secret", roll_no="22MECH11", branch="MECH")
        db.add_embedding(pid_o, emb_other, "straight")

        sharp_crop = _make_textured_face(180, brightness=135)
        snap_url = _make_jpeg_data_url(np.full((480, 640, 3), 130, dtype=np.uint8))

        class FakeDetector:
            def detect_all(self, img, margin=0.25, max_faces=5):
                return [{"crop": sharp_crop, "bbox": (80, 100, 260, 280), "raw_bbox": (100, 120, 240, 260), "score": 0.99}]

        class FakePose:
            def __init__(self):
                self.ear = 0.30
                self.yaw = 0.0

            def analyze_all(self, img):
                return [{"pose": (self.yaw, 0.0, 0.0), "yaw": self.yaw, "pitch": 0.0, "roll": 0.0, "ear": self.ear, "left_ear": self.ear, "right_ear": self.ear, "center": (170.0, 190.0), "bbox": (100, 120, 240, 260)}]

        fake_det = FakeDetector()
        fake_pose = FakePose()

        # 1) Moderate match (dist ~0.55) requires 2 frames -> Frame 1 is "scanning" with ZERO identity leak
        q_mod = l2_normalize(emb_surya * 0.45 + np.eye(1, 512, 9, dtype=np.float32).ravel() * 0.893)
        self.client.put("/api/settings", json={"liveness_required": True})

        with (
            patch.object(web_app, "_get_detector", return_value=fake_det),
            patch.object(web_app, "_get_pose_estimator", return_value=fake_pose),
        ):
            with patch.object(web_app, "get_embedding", return_value=q_mod):
                r_scan = self.client.post(
                    "/api/recognize/frame",
                    json={"image": snap_url, "session_id": "priv-1"},
                ).get_json()
                raw_scan = json.dumps(r_scan)
                self.assertEqual(r_scan["faces"][0]["state"], "scanning")
                self.assertEqual(r_scan["faces"][0]["display_label"], "Scanning...")
                self.assertNotIn("Surya Secret", raw_scan)
                self.assertNotIn("22CSD77", raw_scan)
                self.assertNotIn("CSD", raw_scan)
                self.assertNotIn("person", r_scan["faces"][0])
                self.assertNotIn("name", r_scan["faces"][0])

                # Frame 2 reaches confirmation (2/2), but liveness is required -> "blink_required" with ZERO leak
                fake_pose.yaw = 0.7
                r_blink = self.client.post(
                    "/api/recognize/frame",
                    json={"image": snap_url, "session_id": "priv-1"},
                ).get_json()
                raw_blink = json.dumps(r_blink)
                self.assertEqual(r_blink["faces"][0]["state"], "blink_required")
                self.assertEqual(r_blink["faces"][0]["display_label"], "Verifying... Blink to confirm")
                self.assertNotIn("Surya Secret", raw_blink)
                self.assertNotIn("22CSD77", raw_blink)
                self.assertNotIn("CSD", raw_blink)
                self.assertNotIn("person", r_blink["faces"][0])

            # Unknown face -> "Unrecognized" with ZERO leak
            with patch.object(web_app, "get_embedding", return_value=emb_unknown):
                r_unk = self.client.post(
                    "/api/recognize/frame",
                    json={"image": snap_url, "session_id": "priv-unk"},
                ).get_json()
                self.assertEqual(r_unk["faces"][0]["state"], "unknown")
                self.assertEqual(r_unk["faces"][0]["display_label"], "Unrecognized")
                self.assertNotIn("person", r_unk["faces"][0])

            # Now blink completes -> fast-track match confirms immediately with full person object
            with patch.object(web_app, "get_embedding", return_value=emb_surya):
                fake_pose.ear = 0.17
                self.client.post("/api/recognize/frame", json={"image": snap_url, "session_id": "priv-1"})
                fake_pose.ear = 0.29
                r_verified = self.client.post(
                    "/api/recognize/frame",
                    json={"image": snap_url, "session_id": "priv-1"},
                ).get_json()
                self.assertTrue(r_verified["matched"])
                self.assertTrue(r_verified["logged"])
                self.assertEqual(r_verified["faces"][0]["state"], "marked")
                self.assertEqual(r_verified["faces"][0]["person"]["name"], "Surya Secret")
                self.assertEqual(r_verified["faces"][0]["person"]["roll_no"], "22CSD77")
                self.assertEqual(r_verified["faces"][0]["person"]["branch"], "CSD")

                # Subsequent frame within 2.5s skips ArcFace and returns already_marked
                with patch.object(web_app, "get_embedding", side_effect=AssertionError("Should skip re-embedding")):
                    r_repeat = self.client.post(
                        "/api/recognize/frame",
                        json={"image": snap_url, "session_id": "priv-1"},
                    ).get_json()
                self.assertEqual(r_repeat["faces"][0]["state"], "already_marked")
                self.assertFalse(r_repeat["logged"])
                self.assertEqual(r_repeat["faces"][0]["person"]["roll_no"], "22CSD77")

    def test_branch_filtering_summary_roster_absent_and_csv(self):
        p1 = db.add_person("Asha", roll_no="22CSD01", branch="CSD")
        p2 = db.add_person("Kiran", roll_no="22CSD02", branch="CSD")
        p3 = db.add_person("Meera", roll_no="22CSE01", branch="CSE")
        today = datetime.now().date().isoformat()
        now_dt = datetime.now().replace(hour=9, minute=20, second=0, microsecond=0)

        db.process_attendance_scan(p1, confidence=95.0, liveness_verified=True, now=now_dt)
        db.process_attendance_scan(p3, confidence=94.0, liveness_verified=True, now=now_dt)

        sum_csd = self.client.get(f"/api/summary?date={today}&branch=CSD").get_json()
        self.assertEqual(sum_csd["enrolled"], 2)
        self.assertEqual(sum_csd["present_today"], 1)
        self.assertEqual(sum_csd["absent_today"], 1)
        breakdown = {b["branch"]: b for b in sum_csd["branch_breakdown"]}
        self.assertEqual(breakdown["CSD"]["present"], 1)
        self.assertEqual(breakdown["CSD"]["enrolled"], 2)
        self.assertEqual(breakdown["CSE"]["present"], 1)

        roster_csd = self.client.get("/api/roster?branch=CSD").get_json()
        self.assertEqual({r["name"] for r in roster_csd}, {"Asha", "Kiran"})

        absent_csd = self.client.get(f"/api/attendance/absent?date={today}&branch=CSD").get_json()
        self.assertEqual([a["name"] for a in absent_csd], ["Kiran"])

        csv_csd = self.client.get(f"/api/attendance/export?date={today}&branch=CSD")
        self.assertEqual(csv_csd.status_code, 200)
        text = csv_csd.data.decode("utf-8")
        csv_csd.close()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        self.assertEqual(lines[0], "Roll No,Name,Branch,Date,Time,Status,Method")
        self.assertEqual(len(lines), 2)
        self.assertIn("22CSD01,Asha,CSD", lines[1])

    def test_pages_health_settings_manual_trends_and_delete(self):
        for route in ("/", "/enroll", "/recognize"):
            self.assertEqual(self.client.get(route).status_code, 200)

        health = self.client.get("/api/health").get_json()
        self.assertTrue(health["ok"])
        self.assertIn("ready", health)

        bad_set = self.client.put("/api/settings", json={"work_start_time": "bad"})
        self.assertEqual(bad_set.status_code, 400)
        good_set = self.client.put(
            "/api/settings",
            json={"checkout_enabled": True, "liveness_required": False},
        ).get_json()
        self.assertTrue(good_set["settings"]["checkout_enabled"])
        self.assertFalse(good_set["settings"]["liveness_required"])

        p1 = db.add_person("Test Student", roll_no="22ECE11", branch="ECE")
        today = datetime.now().date().isoformat()
        manual = self.client.post(
            "/api/attendance/manual",
            json={"person_id": p1, "date": today, "status": "Excused"},
        ).get_json()
        self.assertTrue(manual["ok"])
        rec_id = manual["record"]["id"]
        self.assertTrue(
            self.client.put(f"/api/attendance/{rec_id}", json={"status": "Present"}).get_json()["ok"]
        )
        trends = self.client.get(f"/api/attendance/trends?days=7&end={today}&branch=ECE").get_json()
        self.assertEqual(len(trends), 7)
        self.assertEqual(trends[-1]["present"], 1)
        self.assertTrue(self.client.delete(f"/api/attendance/{rec_id}").get_json()["ok"])


if __name__ == "__main__":
    unittest.main()
