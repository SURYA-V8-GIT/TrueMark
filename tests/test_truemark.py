"""
Automated unit and Flask API integration tests for TrueMark.

Uses isolated temporary SQLite databases and export directories so
`data/truemark.db` and `data/attendance/` are never modified.
"""

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np

from src import config as app_config
from src import database as db
from src import web_app
from src.face_detector import (
    align_face_crop,
    assess_frame_quality,
    assess_recognition_quality,
    normalize_lighting_clahe,
)
from src.face_embedder import EmbeddingCache, l2_normalize
from src.liveness import LivenessVerifier, extract_ears_from_landmarks
from src.spoof_detector import MobileScreenSpoofDetector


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


class IsolatedTrueMarkTestCase(unittest.TestCase):
    """Base test case redirecting SQLite and CSV exports to an isolated temp directory."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

        self._orig_db_path = db.DB_PATH
        self._orig_att_dir = db.ATTENDANCE_DIR
        self._orig_cfg_att_dir = app_config.ATTENDANCE_DIR
        self._orig_def_csv = db.DEFAULT_EXPORT_CSV

        db.DB_PATH = self.tmp_path / "test_truemark.db"
        test_att_dir = self.tmp_path / "attendance"
        test_att_dir.mkdir(parents=True, exist_ok=True)
        db.ATTENDANCE_DIR = test_att_dir
        app_config.ATTENDANCE_DIR = test_att_dir
        db.DEFAULT_EXPORT_CSV = test_att_dir / "truemark_attendance.csv"

        web_app._embedding_cache.invalidate()
        web_app._clear_runtime_trackers()
        db.init_db()
        self.client = web_app.app.test_client()

    def tearDown(self) -> None:
        db.DB_PATH = self._orig_db_path
        db.ATTENDANCE_DIR = self._orig_att_dir
        app_config.ATTENDANCE_DIR = self._orig_cfg_att_dir
        db.DEFAULT_EXPORT_CSV = self._orig_def_csv
        web_app._embedding_cache.invalidate()
        web_app._clear_runtime_trackers()
        self._tmp.cleanup()


class TestDatabaseMigrationsCutoffAndOverrides(IsolatedTrueMarkTestCase):
    def test_additive_migration_deduplicates_and_migrates_930_cutoff(self):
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
            CREATE TABLE settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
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
            "INSERT INTO attendance (person_id, timestamp) VALUES (1, '2026-11-28T09:40:00')"
        )
        conn.execute(
            "INSERT INTO attendance (person_id, timestamp) VALUES (1, '2026-11-28T09:15:00')"
        )
        # Untouched legacy 9:30 + 15m grace default
        conn.execute("INSERT INTO settings (key, value) VALUES ('work_start_time', '09:30')")
        conn.execute("INSERT INTO settings (key, value) VALUES ('late_grace_minutes', '15')")
        conn.commit()
        conn.close()

        db.DB_PATH = legacy_db
        db.init_db()

        verify = sqlite3.connect(legacy_db)
        att_cols = {r[1] for r in verify.execute("PRAGMA table_info(attendance)").fetchall()}
        indexes = {r[0] for r in verify.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}

        self.assertIn("date", att_cols)
        self.assertIn("original_status", att_cols)
        self.assertIn("override_reason", att_cols)
        self.assertIn("updated_at", att_cols)
        self.assertIn("idx_attendance_unique_day", indexes)
        self.assertIn("idx_attendance_date", indexes)
        self.assertIn("idx_attendance_date_person", indexes)
        self.assertIn("idx_embeddings_person_id", indexes)
        self.assertIn("idx_people_roll_no", indexes)
        self.assertIn("idx_people_branch", indexes)

        rows = verify.execute("SELECT timestamp, date FROM attendance").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0], ("2026-11-28T09:15:00", "2026-11-28"))
        verify.close()

        conn_chk = db.get_connection()
        try:
            self.assertEqual(conn_chk.execute("PRAGMA journal_mode;").fetchone()[0].lower(), "wal")
            self.assertEqual(conn_chk.execute("PRAGMA busy_timeout;").fetchone()[0], 15000)
        finally:
            conn_chk.close()

        settings = db.get_settings()
        self.assertEqual(settings["work_start_time"], "09:30")
        self.assertEqual(settings["late_grace_minutes"], 0)
        self.assertEqual(settings["recognition_threshold"], 0.58)

    def test_exact_930_cutoff_and_concurrent_unique_lock(self):
        defaults = db.get_settings()
        self.assertEqual(defaults["work_start_time"], "09:30")
        self.assertEqual(defaults["late_grace_minutes"], 0)
        self.assertFalse(defaults["checkout_enabled"])

        p_exact = db.add_person("Exact Student", roll_no="22CSD01", branch="CSD")
        p_one_sec = db.add_person("OneSec Student", roll_no="22CSE02", branch="CSE")
        p_five_min = db.add_person("FiveMin Student", roll_no="22ECE03", branch="ECE")

        # 09:30:00 -> Present
        s_exact = db.process_attendance_scan(
            p_exact, confidence=95.0, liveness_verified=True, now=datetime(2026, 11, 30, 9, 30, 0)
        )
        self.assertEqual(s_exact["status"], "Present")

        # 09:30:01 -> Late
        s_sec = db.process_attendance_scan(
            p_one_sec, confidence=95.0, liveness_verified=True, now=datetime(2026, 11, 30, 9, 30, 1)
        )
        self.assertEqual(s_sec["status"], "Late")

        # 09:35:00 -> Late
        s_five = db.process_attendance_scan(
            p_five_min, confidence=95.0, liveness_verified=True, now=datetime(2026, 11, 30, 9, 35, 0)
        )
        self.assertEqual(s_five["status"], "Late")

        # Concurrent scans on same day never duplicate
        p_conc = db.add_person("Concurrent Student", roll_no="22CSM99", branch="CSM")
        scan_dt = datetime(2026, 11, 30, 9, 25, 0)

        def _worker(_idx):
            return db.process_attendance_scan(
                p_conc, confidence=95.0, liveness_verified=True, now=scan_dt
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(10)))

        self.assertEqual(sum(1 for r in results if r["state"] == "marked" and r["logged"]), 1)
        self.assertEqual(sum(1 for r in results if r["state"] == "already_marked" and not r["logged"]), 9)

    def test_admin_override_preserves_original_status_reason_and_csv(self):
        pid = db.add_person("Bus Rider", roll_no="22CSD88", branch="CSD")
        scan = db.process_attendance_scan(
            pid, confidence=94.0, liveness_verified=True, now=datetime(2026, 11, 30, 9, 35, 0)
        )
        self.assertEqual(scan["status"], "Late")
        rec_id = scan["record_id"]

        # First override: Late -> Present ("College bus delay")
        r1 = self.client.put(
            f"/api/attendance/{rec_id}",
            json={"status": "Present", "override_reason": "College bus delay"},
        )
        self.assertEqual(r1.status_code, 200)
        rec1 = r1.get_json()["record"]
        self.assertEqual(rec1["status"], "Present")
        self.assertEqual(rec1["original_status"], "Late")
        self.assertEqual(rec1["override_reason"], "College bus delay")
        self.assertTrue(bool(rec1["updated_at"]))

        # Second override: Present -> Excused ("Medical") keeps original_status == "Late"
        r2 = self.client.put(
            f"/api/attendance/{rec_id}",
            json={"status": "Excused", "override_reason": "Medical"},
        )
        self.assertEqual(r2.status_code, 200)
        rec2 = r2.get_json()["record"]
        self.assertEqual(rec2["status"], "Excused")
        self.assertEqual(rec2["original_status"], "Late")
        self.assertEqual(rec2["override_reason"], "Medical")

        # CSV export includes Original Status and Reason columns
        csv_resp = self.client.get("/api/attendance/export?date=2026-11-30")
        self.assertEqual(csv_resp.status_code, 200)
        text = csv_resp.data.decode("utf-8-sig")
        csv_resp.close()
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        self.assertEqual(
            lines[0],
            "Roll No,Name,Branch,Date,Time,Status,Original Status,Reason,Method",
        )
        self.assertIn("22CSD88,Bus Rider,CSD,2026-11-30,09:35:00,Excused,Late,Medical,face", lines[1])

        # Student history API reflects override audit trail
        hist_resp = self.client.get(f"/api/roster/{pid}/history")
        self.assertEqual(hist_resp.status_code, 200)
        hist = hist_resp.get_json()
        self.assertTrue(hist["ok"])
        self.assertEqual(hist["stats"]["total_days_marked"], 1)
        self.assertEqual(hist["stats"]["excused_count"], 1)
        self.assertEqual(hist["history"][0]["original_status"], "Late")
        self.assertEqual(hist["history"][0]["override_reason"], "Medical")
        self.assertEqual(self.client.get("/api/roster/999999/history").status_code, 404)


class TestLivenessAndVectorizedCache(unittest.TestCase):
    def test_snappy_ear_blink_and_static_rejection(self):
        lm_open = _make_landmarks_478(0.42)
        avg_ear, _, _ = extract_ears_from_landmarks(lm_open, 640, 480)
        self.assertGreater(avg_ear, 0.245)

        lm_closed = _make_landmarks_478(0.18)
        closed_ear, _, _ = extract_ears_from_landmarks(lm_closed, 640, 480)
        self.assertLess(closed_ear, 0.225)

        verifier = LivenessVerifier(challenge_policy="blink")
        sid = "snappy-blink"
        tid = verifier.match_or_create_track(sid, (100, 100, 300, 300), 800.0, now=1.0)
        verifier.update(sid, tid, ear=0.28, yaw=0.0, pitch=0.0, now=1.1)
        verifier.update(sid, tid, ear=0.21, yaw=0.5, pitch=0.2, now=1.2)
        res = verifier.update(sid, tid, ear=0.26, yaw=1.0, pitch=0.4, now=1.3)
        self.assertTrue(res.blink_detected)
        self.assertTrue(res.liveness_verified)

        tid_static = verifier.match_or_create_track("static-sess", (400, 100, 580, 280), 800.0, now=2.0)
        for i in range(8):
            st = verifier.update("static-sess", tid_static, ear=0.29, yaw=2.0, pitch=-1.0, now=2.1 + i * 0.1)
        self.assertTrue(st.is_static)
        self.assertFalse(st.liveness_verified)

    def test_liveness_turn_and_randomized_challenges(self):
        turn_verifier = LivenessVerifier(challenge_policy="turn")
        tid = turn_verifier.match_or_create_track("turn-sess", (100, 100, 300, 300), 800.0, now=1.0)
        # Blinking alone must NOT satisfy a head-turn challenge (defeats blinking phone videos)
        turn_verifier.update("turn-sess", tid, ear=0.29, yaw=1.0, pitch=0.0, now=1.1)
        turn_verifier.update("turn-sess", tid, ear=0.18, yaw=1.5, pitch=0.1, now=1.2)
        res_blink_only = turn_verifier.update("turn-sess", tid, ear=0.29, yaw=2.0, pitch=0.2, now=1.3)
        self.assertFalse(res_blink_only.liveness_verified)
        self.assertEqual(res_blink_only.challenge_type, "turn")
        self.assertEqual(res_blink_only.challenge_prompt, "Verifying... Turn head slightly")

        # Turning >= 10 degrees from initial yaw confirms liveness
        res_turned = turn_verifier.update("turn-sess", tid, ear=0.29, yaw=13.5, pitch=0.5, now=1.4)
        self.assertTrue(res_turned.turn_detected)
        self.assertTrue(res_turned.liveness_verified)

        # Randomized policy assigns both blink and turn challenges across tracks
        rand_verifier = LivenessVerifier(challenge_policy="random")
        seen = set()
        for i in range(24):
            rtid = rand_verifier.match_or_create_track(f"rand-{i}", (100, 100, 260, 260), 800.0, now=5.0 + i)
            st = rand_verifier.update(f"rand-{i}", rtid, ear=0.29, yaw=0.0, pitch=0.0, now=5.1 + i)
            seen.add(st.challenge_type)
        self.assertEqual(seen, {"blink", "turn"})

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

        res_fast = cache.match(v1, threshold=0.68, margin_ratio=0.15)
        self.assertTrue(res_fast["matched"])
        self.assertTrue(res_fast["fast_track"])

        q_mod = l2_normalize(v1 * 0.45 + np.eye(1, 512, 9, dtype=np.float32).ravel() * 0.893)
        res_mod = cache.match(q_mod, threshold=0.68, margin_ratio=0.15)
        self.assertTrue(res_mod["matched"])
        self.assertFalse(res_mod["fast_track"])

        dim_crop = _make_textured_face(160, brightness=35)
        norm_dim, applied_dim, _ = normalize_lighting_clahe(dim_crop)
        self.assertTrue(applied_dim)
        self.assertEqual(norm_dim.shape, dim_crop.shape)

        closeup_frame = _make_textured_face(480, brightness=130)
        q_close = assess_frame_quality(closeup_frame, closeup_frame, raw_bbox=(10, 10, 470, 470))
        self.assertTrue(q_close["passed"])


class TestSearchReimagePrivacyAndRoutes(IsolatedTrueMarkTestCase):
    def test_roster_search_and_reimage_append_replace(self):
        sharp_crop = _make_textured_face(180, brightness=135)
        snap_url = _make_jpeg_data_url(np.full((480, 640, 3), 130, dtype=np.uint8))

        emb_1 = np.zeros(512, dtype=np.float32)
        emb_1[0] = 1.0
        emb_2 = np.zeros(512, dtype=np.float32)
        emb_2[1] = 1.0
        emb_3 = np.zeros(512, dtype=np.float32)
        emb_3[2] = 1.0

        class FakeDetector:
            def detect_all(self, img, margin=0.25, max_faces=5):
                return [{"crop": sharp_crop, "bbox": (80, 100, 260, 280), "raw_bbox": (100, 120, 240, 260), "score": 0.99}]

        class EmptyDetector:
            def detect_all(self, img, margin=0.25, max_faces=5):
                return []

        class FakePose:
            def analyze_all(self, img):
                return [{"pose": (0.0, 0.0, 0.0), "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "ear": 0.30, "left_ear": 0.30, "right_ear": 0.30, "center": (170.0, 190.0), "bbox": (100, 120, 240, 260)}]

        with (
            patch.object(web_app, "_get_detector", return_value=FakeDetector()),
            patch.object(web_app, "_get_pose_estimator", return_value=FakePose()),
            patch.object(web_app, "get_embedding", side_effect=[emb_1, emb_2, emb_3]),
        ):
            r1 = self.client.post(
                "/api/enroll/capture",
                json={"name": "Asha Rao", "roll_no": "22csd01", "branch": "CSD", "pose_label": "straight", "image": snap_url},
            ).get_json()
            self.assertTrue(r1["ok"])
            pid_asha = r1["person_id"]

            r2 = self.client.post(
                "/api/enroll/capture",
                json={"name": "Vikram Sen", "roll_no": "22ece55", "branch": "ECE", "pose_label": "straight", "image": snap_url},
            ).get_json()
            self.assertTrue(r2["ok"])

            # Instant search by Roll No and by Name
            by_roll = self.client.get("/api/roster?q=CSD01").get_json()
            self.assertEqual([s["name"] for s in by_roll], ["Asha Rao"])
            by_name = self.client.get("/api/roster?q=vikram").get_json()
            self.assertEqual([s["roll_no"] for s in by_name], ["22ECE55"])

            # Re-Image Append adds pose (count 1 -> 2)
            app_resp = self.client.post(
                "/api/enroll/capture",
                json={"mode": "reimage", "pose_action": "append", "person_id": pid_asha, "pose_label": "left", "image": snap_url},
            ).get_json()
            self.assertTrue(app_resp["ok"])
            self.assertEqual(app_resp["embedding_count"], 2)

        # Failed replace (no face detected) MUST preserve existing 2 embeddings
        with (
            patch.object(web_app, "_get_detector", return_value=EmptyDetector()),
            patch.object(web_app, "_get_pose_estimator", return_value=FakePose()),
        ):
            fail_rep = self.client.post(
                "/api/enroll/capture",
                json={"mode": "reimage", "pose_action": "replace", "person_id": pid_asha, "pose_label": "straight", "image": snap_url},
            ).get_json()
            self.assertFalse(fail_rep["ok"])
            roster_now = self.client.get("/api/roster?q=22CSD01").get_json()
            self.assertEqual(roster_now[0]["embedding_count"], 2)

        # Successful replace atomically swaps 2 old poses for 1 fresh pose and invalidates cache
        old_epoch = db.get_cache_epoch()
        with (
            patch.object(web_app, "_get_detector", return_value=FakeDetector()),
            patch.object(web_app, "_get_pose_estimator", return_value=FakePose()),
            patch.object(web_app, "get_embedding", return_value=emb_3),
        ):
            rep_resp = self.client.post(
                "/api/enroll/capture",
                json={"mode": "reimage", "pose_action": "replace", "person_id": pid_asha, "pose_label": "straight", "image": snap_url},
            ).get_json()
            self.assertTrue(rep_resp["ok"])
            self.assertEqual(rep_resp["embedding_count"], 1)
            self.assertGreater(db.get_cache_epoch(), old_epoch)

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
        self.client.put("/api/settings", json={"liveness_required": True, "spoof_shield_enabled": False})

        with (
            patch.object(web_app, "_get_detector", return_value=fake_det),
            patch.object(web_app, "_get_pose_estimator", return_value=fake_pose),
        ):
            # Pending active liveness must NOT call ArcFace and must leak ZERO identity
            with patch.object(web_app, "get_embedding", return_value=emb_surya) as embed_spy:
                r_pending = self.client.post(
                    "/api/recognize/frame",
                    json={"image": snap_url, "session_id": "priv-1"},
                ).get_json()
                raw_pending = json.dumps(r_pending)
                self.assertEqual(r_pending["faces"][0]["state"], "blink_required")
                self.assertIn(
                    r_pending["faces"][0]["display_label"],
                    ("Verifying... Blink to confirm", "Verifying... Turn head slightly"),
                )
                embed_spy.assert_not_called()
                self.assertNotIn("Surya Secret", raw_pending)
                self.assertNotIn("22CSD77", raw_pending)
                self.assertNotIn("CSD", raw_pending)

                # Satisfy randomized active liveness challenge first
                if r_pending["faces"][0].get("challenge") == "turn":
                    fake_pose.yaw = 13.0
                else:
                    fake_pose.ear = 0.17
                    self.client.post("/api/recognize/frame", json={"image": snap_url, "session_id": "priv-1"})
                    fake_pose.ear = 0.29

                # Post-liveness consensus frames 1 & 2 stay neutral ("Scanning...") with ZERO leak
                r_vote1 = self.client.post(
                    "/api/recognize/frame",
                    json={"image": snap_url, "session_id": "priv-1"},
                ).get_json()
                raw_v1 = json.dumps(r_vote1)
                self.assertEqual(r_vote1["faces"][0]["state"], "scanning")
                self.assertEqual(r_vote1["faces"][0]["display_label"], "Scanning...")
                self.assertFalse(r_vote1["logged"])
                self.assertNotIn("Surya Secret", raw_v1)
                self.assertNotIn("22CSD77", raw_v1)

                fake_pose.yaw += 0.4
                r_vote2 = self.client.post(
                    "/api/recognize/frame",
                    json={"image": snap_url, "session_id": "priv-1"},
                ).get_json()
                raw_v2 = json.dumps(r_vote2)
                self.assertEqual(r_vote2["faces"][0]["state"], "scanning")
                self.assertFalse(r_vote2["logged"])
                self.assertNotIn("Surya Secret", raw_v2)

                # 3rd consecutive consensus frame confirms identity & logs attendance
                fake_pose.yaw += 0.4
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
                calls_before_cooldown = embed_spy.call_count

                # Subsequent frame inside cooldown skips ArcFace completely
                fake_pose.yaw += 0.3
                r_cool = self.client.post(
                    "/api/recognize/frame",
                    json={"image": snap_url, "session_id": "priv-1"},
                ).get_json()
                self.assertEqual(r_cool["faces"][0]["state"], "already_marked")
                self.assertFalse(r_cool["logged"])
                self.assertEqual(embed_spy.call_count, calls_before_cooldown)

            # In Fast Kiosk Mode, unrecognized embeddings return unknown without leaking roster data
            self.client.put("/api/settings", json={"liveness_required": False})
            with patch.object(web_app, "get_embedding", return_value=emb_unknown):
                r_unk = self.client.post(
                    "/api/recognize/frame",
                    json={"image": snap_url, "session_id": "priv-unk"},
                ).get_json()
                raw_unk = json.dumps(r_unk)
                self.assertEqual(r_unk["faces"][0]["state"], "unknown")
                self.assertEqual(r_unk["faces"][0]["display_label"], "Unrecognized")
                self.assertNotIn("Surya Secret", raw_unk)
                self.assertNotIn("Other Secret", raw_unk)

    def test_pages_static_assets_branch_filters_and_trends(self):
        for route in ("/", "/enroll", "/recognize"):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200)

        for asset in ("/static/css/app.css", "/static/js/app.js"):
            resp = self.client.get(asset)
            self.assertEqual(resp.status_code, 200)
            self.assertIn("max-age=86400", resp.headers.get("Cache-Control", ""))
            resp.close()

        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertIn("no-store", health.headers.get("Cache-Control", ""))

        p1 = db.add_person("Asha", roll_no="22CSD01", branch="CSD")
        p2 = db.add_person("Kiran", roll_no="22CSD02", branch="CSD")
        db.add_person("Meera", roll_no="22CSE01", branch="CSE")
        today = datetime.now().date().isoformat()
        db.process_attendance_scan(p1, confidence=95.0, liveness_verified=True, now=datetime.now().replace(hour=9, minute=20, second=0, microsecond=0))

        sum_csd = self.client.get(f"/api/summary?date={today}&branch=CSD").get_json()
        self.assertEqual(sum_csd["enrolled"], 2)
        self.assertEqual(sum_csd["present_today"], 1)
        self.assertEqual(sum_csd["absent_today"], 1)

        absent_csd = self.client.get(f"/api/attendance/absent?date={today}&branch=CSD").get_json()
        self.assertEqual([a["name"] for a in absent_csd], ["Kiran"])

        trends = self.client.get(f"/api/attendance/trends?days=7&end={today}&branch=CSD").get_json()
        self.assertEqual(len(trends), 7)
        self.assertEqual(trends[-1]["present"], 1)


def _make_mobile_screen_frame(width: int = 640, height: int = 480) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """
    Create a synthetic frame depicting a face displayed inside a smartphone:
    dark outer background, crisp rectangular dark bezel around a bright cool
    screen interior, periodic Moire stripes, and non-eye glass specular glare.
    """
    img = np.full((height, width, 3), 24, dtype=np.uint8)
    # Dark phone body / outer chassis (inside 55% expanded region around bbox)
    cv2.rectangle(img, (150, 46), (490, 434), (16, 18, 22), -1)
    # Bright cool-tinted backlit display interior
    cv2.rectangle(img, (172, 70), (468, 410), (234, 220, 206), -1)

    # Face drawn on display before overlaying display pixel grid & glass glare
    cv2.ellipse(img, (320, 235), (65, 82), 0, 0, 360, (198, 178, 165), -1)
    cv2.circle(img, (295, 215), 8, (40, 38, 35), -1)
    cv2.circle(img, (345, 215), 8, (40, 38, 35), -1)
    cv2.rectangle(img, (298, 272), (342, 282), (75, 58, 55), -1)

    # Periodic diagonal/vertical OLED Moire pattern across the entire lit display
    yy, xx = np.mgrid[70:410, 172:468]
    moire = (24.0 * np.sin(xx * 0.90 + yy * 0.22)).astype(np.int16)
    region = img[70:410, 172:468].astype(np.int16)
    img[70:410, 172:468] = np.clip(region + moire[:, :, None], 0, 255).astype(np.uint8)

    # Bright specular glare outside eye bands (forehead & right cheek of screen glass)
    cv2.circle(img, (240, 150), 26, (254, 254, 252), -1)
    cv2.circle(img, (380, 315), 24, (253, 253, 251), -1)

    bbox = (225, 130, 415, 345)
    return img, bbox


def _make_natural_face_frame(width: int = 640, height: int = 480) -> tuple[np.ndarray, tuple[int, int, int, int], list]:
    """
    Create a natural-scene synthetic face frame without rectangular phone bezel
    or periodic Moire spikes, with optional eyeglass highlights masked at eyes.
    """
    yy, xx = np.mgrid[0:height, 0:width]
    bg_b = np.clip(88 + (yy / height) * 32, 0, 255).astype(np.uint8)
    bg_g = np.clip(98 + (xx / width) * 24, 0, 255).astype(np.uint8)
    bg_r = np.clip(104 + (yy / height) * 20, 0, 255).astype(np.uint8)
    img = cv2.merge((bg_b, bg_g, bg_r))

    # Warm skin oval with natural texture (non-periodic)
    cv2.ellipse(img, (320, 240), (74, 92), 0, 0, 360, (125, 156, 198), -1)
    rng = np.random.default_rng(7)
    skin_tex = rng.integers(-8, 9, size=(180, 140, 3), dtype=np.int16)
    roi = img[150:330, 250:390].astype(np.int16)
    img[150:330, 250:390] = np.clip(roi + skin_tex, 0, 255).astype(np.uint8)

    # Facial features + bright glasses reflection ONLY inside left eye region
    cv2.circle(img, (290, 212), 8, (35, 32, 30), -1)
    cv2.circle(img, (350, 212), 8, (35, 32, 30), -1)
    cv2.circle(img, (292, 208), 5, (252, 252, 252), -1)
    cv2.rectangle(img, (295, 278), (345, 286), (85, 85, 130), -1)

    lms = [(x, y, 0.0) for (x, y) in _make_landmarks_478(0.40)]
    # Position normalized eye landmarks right over (290, 212) and (350, 212)
    lms[33] = (275 / width, 212 / height, 0.03)
    lms[133] = (305 / width, 212 / height, 0.02)
    lms[160] = (285 / width, 204 / height, 0.02)
    lms[144] = (285 / width, 220 / height, 0.02)
    lms[158] = (295 / width, 204 / height, 0.02)
    lms[153] = (295 / width, 220 / height, 0.02)
    lms[362] = (335 / width, 212 / height, 0.02)
    lms[263] = (365 / width, 212 / height, 0.03)
    lms[385] = (345 / width, 204 / height, 0.02)
    lms[380] = (345 / width, 220 / height, 0.02)
    lms[387] = (355 / width, 204 / height, 0.02)
    lms[373] = (355 / width, 220 / height, 0.02)
    # Natural 3D z-depth nose proud of outer face anchors
    lms[1] = (320 / width, 240 / height, -0.06)
    lms[234] = (246 / width, 240 / height, 0.05)
    lms[454] = (394 / width, 240 / height, 0.05)
    lms[152] = (320 / width, 330 / height, 0.04)

    bbox = (210, 115, 430, 365)
    return img, bbox, lms


class TestMobileScreenAntiSpoofing(IsolatedTrueMarkTestCase):
    def test_mobile_screen_spoof_detected_and_natural_face_allowed(self):
        detector = MobileScreenSpoofDetector()
        spoof_img, spoof_bbox = _make_mobile_screen_frame()
        raw_spoof = (245, 150, 395, 325)

        r1 = detector.evaluate(
            spoof_img,
            bbox=spoof_bbox,
            raw_bbox=raw_spoof,
            session_id="sd-1",
            track_id=10,
            sensitivity="balanced",
            now=1.0,
        )
        # Frame 1 escalates via borderline so single-frame fast-track cannot mark attendance
        self.assertGreater(r1["signals"]["bezel"], 0.50)
        self.assertGreater(r1["signals"]["moire"], 0.40)
        self.assertTrue(r1["borderline"] or r1["is_spoof"])

        r2 = detector.evaluate(
            spoof_img,
            bbox=spoof_bbox,
            raw_bbox=raw_spoof,
            session_id="sd-1",
            track_id=10,
            sensitivity="balanced",
            now=1.2,
        )
        self.assertTrue(r2["is_spoof"])
        self.assertGreaterEqual(r2["spoof_score"], 0.56)
        self.assertIn("screen_bezel", r2["triggers"])

        # Natural live student frame (even with eyeglasses reflection over eyes) stays clean
        nat_img, nat_bbox, nat_lms = _make_natural_face_frame()
        raw_nat = (246, 148, 394, 332)
        for step in range(3):
            rn = detector.evaluate(
                nat_img,
                bbox=nat_bbox,
                raw_bbox=raw_nat,
                landmarks=nat_lms,
                session_id="nat-1",
                track_id=20,
                sensitivity="balanced",
                now=2.0 + step * 0.2,
            )
            self.assertFalse(rn["is_spoof"])
            self.assertFalse(rn["borderline"])
            self.assertLess(rn["spoof_score"], 0.40)

    def test_spoof_blocks_before_attendance_and_logs_debounced_audit(self):
        emb_victim = np.zeros(512, dtype=np.float32)
        emb_victim[0] = 1.0
        pid = db.add_person("Victim Student", roll_no="22CSD99", branch="CSD")
        db.add_embedding(pid, emb_victim, "straight")

        spoof_img, spoof_bbox = _make_mobile_screen_frame()
        spoof_url = _make_jpeg_data_url(spoof_img)
        crop = spoof_img[spoof_bbox[1] : spoof_bbox[3], spoof_bbox[0] : spoof_bbox[2]]

        class SpoofFakeDetector:
            def detect_all(self, img, margin=0.25, max_faces=5):
                return [
                    {
                        "crop": crop,
                        "bbox": spoof_bbox,
                        "raw_bbox": (245, 150, 395, 325),
                        "score": 0.99,
                    }
                ]

        class SpoofFakePose:
            def analyze_all(self, img):
                return [
                    {
                        "pose": (1.0, 0.0, 0.0),
                        "yaw": 1.0,
                        "pitch": 0.0,
                        "roll": 0.0,
                        "ear": 0.30,
                        "left_ear": 0.30,
                        "right_ear": 0.30,
                        "center": (320.0, 237.0),
                        "bbox": (245, 150, 395, 325),
                    }
                ]

        # Even in Fast Kiosk Mode (liveness_required=False), Mobile Screen Shield must block
        self.client.put(
            "/api/settings",
            json={
                "liveness_required": False,
                "spoof_shield_enabled": True,
                "spoof_sensitivity": "balanced",
            },
        )
        web_app._clear_runtime_trackers()

        with (
            patch.object(web_app, "_get_detector", return_value=SpoofFakeDetector()),
            patch.object(web_app, "_get_pose_estimator", return_value=SpoofFakePose()),
            patch.object(web_app, "get_embedding", return_value=emb_victim) as embed_spy,
            patch.object(db, "process_attendance_scan", wraps=db.process_attendance_scan) as scan_spy,
        ):
            r1 = self.client.post(
                "/api/recognize/frame",
                json={"image": spoof_url, "session_id": "atk-1"},
            ).get_json()
            self.assertFalse(r1["logged"])
            self.assertNotIn("Victim Student", json.dumps(r1))

            r2 = self.client.post(
                "/api/recognize/frame",
                json={"image": spoof_url, "session_id": "atk-1"},
            ).get_json()
            raw_r2 = json.dumps(r2)
            self.assertEqual(r2["faces"][0]["state"], "spoof_blocked")
            self.assertTrue(r2["spoof_blocked"])
            self.assertIn("Spoof Blocked", r2["display_label"])
            self.assertNotIn("Victim Student", raw_r2)
            self.assertNotIn("22CSD99", raw_r2)
            self.assertNotIn("CSD", raw_r2)

            # Rapid consecutive 3rd spoof frame must stay debounced in spoof_logs
            r3 = self.client.post(
                "/api/recognize/frame",
                json={"image": spoof_url, "session_id": "atk-1"},
            ).get_json()
            self.assertEqual(r3["faces"][0]["state"], "spoof_blocked")
            embed_spy.assert_not_called()
            scan_spy.assert_not_called()

        today = datetime.now().date().isoformat()
        logs_resp = self.client.get(f"/api/spoof-logs?date={today}").get_json()
        self.assertEqual(logs_resp["total"], 1)
        self.assertEqual(len(logs_resp["logs"]), 1)
        self.assertIn("screen_bezel", logs_resp["logs"][0]["triggers"])

        summary = self.client.get(f"/api/summary?date={today}").get_json()
        self.assertEqual(summary["blocked_spoofs_today"], 1)
        self.assertEqual(summary["present_today"], 0)

        # Settings validation + sensitivity update
        bad_set = self.client.put("/api/settings", json={"spoof_sensitivity": "invalid"})
        self.assertEqual(bad_set.status_code, 400)
        good_set = self.client.put(
            "/api/settings",
            json={"spoof_sensitivity": "strict", "spoof_shield_enabled": True},
        )
        self.assertEqual(good_set.status_code, 200)
        self.assertEqual(good_set.get_json()["settings"]["spoof_sensitivity"], "strict")

        # Delete spoof logs endpoint clears audit records & resets summary counter
        del_resp = self.client.delete(f"/api/spoof-logs?date={today}")
        self.assertEqual(del_resp.status_code, 200)
        self.assertEqual(del_resp.get_json()["deleted"], 1)
        summary_after = self.client.get(f"/api/summary?date={today}").get_json()
        self.assertEqual(summary_after["blocked_spoofs_today"], 0)


class TestExportFormatsAndBackfill(IsolatedTrueMarkTestCase):
    def test_csv_utf8_bom_date_backfill_and_native_xlsx_export(self):
        pid = db.add_person("Neha Verma", roll_no="0042", branch="CSE")
        # Insert a legacy row whose `date` column was accidentally left empty
        conn = db.get_connection()
        try:
            conn.execute(
                """
                INSERT INTO attendance (person_id, timestamp, date, status, confidence, liveness_verified, method)
                VALUES (?, '2026-11-30T09:15:42', '', 'Present', 96.5, 1, 'face')
                """,
                (pid,),
            )
            conn.commit()
        finally:
            conn.close()

        # CSV export must contain UTF-8 BOM, valid CSV_HEADERS, and backfilled YYYY-MM-DD + HH:MM:SS
        csv_resp = self.client.get("/api/attendance/export?format=csv&date=2026-11-30")
        self.assertEqual(csv_resp.status_code, 200)
        raw_bytes = csv_resp.data
        csv_resp.close()
        self.assertTrue(raw_bytes.startswith(b"\xef\xbb\xbf"))
        lines = raw_bytes.decode("utf-8-sig").strip().splitlines()
        self.assertEqual(lines[0], ",".join(app_config.CSV_HEADERS))
        self.assertEqual(lines[1], "0042,Neha Verma,CSE,2026-11-30,09:15:42,Present,,,face")

        # Excel (.xlsx) export must return HTTP 200 with valid OpenXML ZIP & explicit widths
        self.assertIn("truemark_attendance_2026-11-30.csv", csv_resp.headers.get("Content-Disposition", ""))

        xlsx_resp = self.client.get("/api/attendance/export?format=xlsx&date=2026-11-30")
        self.assertEqual(xlsx_resp.status_code, 200)
        self.assertIn(
            "spreadsheetml.sheet",
            xlsx_resp.headers.get("Content-Type", ""),
        )
        self.assertIn("truemark_attendance_2026-11-30.xlsx", xlsx_resp.headers.get("Content-Disposition", ""))
        xlsx_bytes = xlsx_resp.data
        xlsx_resp.close()

        with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
            names = set(zf.namelist())
            self.assertIn("[Content_Types].xml", names)
            self.assertIn("xl/workbook.xml", names)
            self.assertIn("xl/styles.xml", names)
            self.assertIn("xl/worksheets/sheet1.xml", names)

            sheet_xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
            self.assertIn("<cols>", sheet_xml)
            self.assertIn('width="15.00"', sheet_xml)
            self.assertIn("0042", sheet_xml)
            self.assertIn("Neha Verma", sheet_xml)
            self.assertIn("2026-11-30", sheet_xml)
            self.assertIn("09:15:42", sheet_xml)
            self.assertIn("Present", sheet_xml)

    def test_empty_db_enroll_quality_five_poses_and_photo_upload(self):
        # Confirm database starts with 0 people and 0 embeddings
        self.assertEqual(self.client.get("/api/roster").get_json(), [])
        self.assertEqual(db.count_people(), 0)
        self.assertEqual(len(db.get_all_embeddings()), 0)

        # Static assets include cache-busting ?v= version tag in HTML templates
        for route in ("/enroll", "/", "/recognize"):
            html = self.client.get(route).data.decode("utf-8")
            self.assertIn("/static/js/app.js?v=", html)
            self.assertIn("/static/css/app.css?v=", html)

        sharp_crop = _make_textured_face(180, brightness=135)
        snap_url = _make_jpeg_data_url(np.full((480, 640, 3), 130, dtype=np.uint8))

        class EmptyEnrollFakeDetector:
            def detect_all(self, img, margin=0.25, max_faces=5):
                return [{"crop": sharp_crop, "bbox": (80, 100, 260, 280), "raw_bbox": (100, 120, 240, 260), "score": 0.99}]

        class EmptyEnrollFakePose:
            def analyze_all(self, img):
                return [{"pose": (0.0, 0.0, 0.0), "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "ear": 0.30, "left_ear": 0.30, "right_ear": 0.30, "center": (170.0, 190.0), "bbox": (100, 120, 240, 260)}]

        emb_student1 = l2_normalize(np.eye(1, 512, 4, dtype=np.float32).ravel())
        emb_student2 = l2_normalize(np.eye(1, 512, 5, dtype=np.float32).ravel())

        with (
            patch.object(web_app, "_get_detector", return_value=EmptyEnrollFakeDetector()),
            patch.object(web_app, "_get_pose_estimator", return_value=EmptyEnrollFakePose()),
        ):
            q_resp = self.client.post("/api/enroll/quality", json={"image": snap_url})
            self.assertEqual(q_resp.status_code, 200)
            q_data = q_resp.get_json()
            self.assertTrue(q_data["ok"])
            self.assertTrue(q_data["face_detected"])
            self.assertTrue(q_data["quality"]["passed"])

            # Guided 5-pose capture from 0-row DB
            with patch.object(web_app, "get_embedding", return_value=emb_student1):
                for expected_cnt, pose_lbl in enumerate(("straight", "left", "right", "chin_up", "chin_down"), start=1):
                    c_resp = self.client.post(
                        "/api/enroll/capture",
                        json={
                            "mode": "new",
                            "name": "Rohan Kulkarni",
                            "roll_no": "22CSE07",
                            "branch": "CSE",
                            "pose_label": pose_lbl,
                            "image": snap_url,
                        },
                    )
                    self.assertEqual(c_resp.status_code, 200)
                    c_data = c_resp.get_json()
                    self.assertTrue(c_data["ok"])
                    self.assertEqual(c_data["embedding_count"], expected_cnt)
                    self.assertEqual(c_data["roll_no"], "22CSE07")
                    self.assertEqual(c_data["branch"], "CSE")

            # Single photo upload for second student right after
            with patch.object(web_app, "get_embedding", return_value=emb_student2):
                up_resp = self.client.post(
                    "/api/enroll/capture",
                    json={
                        "mode": "new",
                        "name": "Priya Nair",
                        "roll_no": "22csd08",
                        "branch": "CSD",
                        "pose_label": "straight",
                        "image": snap_url,
                    },
                )
                self.assertEqual(up_resp.status_code, 200)
                up_data = up_resp.get_json()
                self.assertTrue(up_data["ok"])
                self.assertEqual(up_data["roll_no"], "22CSD08")
                self.assertEqual(up_data["embedding_count"], 1)

        roster = self.client.get("/api/roster").get_json()
        self.assertEqual(len(roster), 2)

    def test_legacy_db_and_csv_migration_preserves_rows(self):
        legacy_prefix = "vision" + "attend"
        old_db = self.tmp_path / f"{legacy_prefix}.db"
        new_db = self.tmp_path / "truemark.db"
        old_csv = self.tmp_path / f"{legacy_prefix}_attendance.csv"
        new_csv = self.tmp_path / "truemark_attendance.csv"

        conn = sqlite3.connect(old_db)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO people VALUES (1, 'Preserved Student')")
        conn.commit()
        conn.close()
        old_csv.write_text("Roll No,Name\n", encoding="utf-8-sig")

        migrated = db.migrate_legacy_files(
            legacy_db=old_db,
            target_db=new_db,
            legacy_csv=old_csv,
            target_csv=new_csv,
        )
        self.assertTrue(migrated)
        self.assertFalse(old_db.exists())
        self.assertTrue(new_db.exists())
        self.assertTrue(new_csv.exists())

        verify = sqlite3.connect(new_db)
        rows = verify.execute("SELECT id, name FROM people").fetchall()
        verify.close()
        self.assertEqual(rows, [(1, "Preserved Student")])


class TestReliableRecognitionAndScalability(IsolatedTrueMarkTestCase):
    def _mock_frame_and_detectors(self):
        frame = np.full((480, 640, 3), 130, dtype=np.uint8)
        crop = _make_textured_face(180, brightness=135)
        frame[100:280, 80:260] = crop
        snap_url = _make_jpeg_data_url(frame)

        class FakeDetector:
            def detect_all(self, img, margin=0.25, max_faces=5):
                return [
                    {
                        "crop": crop,
                        "bbox": (80, 100, 260, 280),
                        "raw_bbox": (100, 120, 240, 260),
                        "score": 0.99,
                    }
                ]

        class FakePose:
            def __init__(self):
                self.pose = (0.0, 0.0, 0.0)

            def analyze_all(self, img):
                return [
                    {
                        "pose": self.pose,
                        "yaw": self.pose[0],
                        "pitch": self.pose[1],
                        "roll": self.pose[2],
                        "ear": 0.30,
                        "left_ear": 0.30,
                        "right_ear": 0.30,
                        "center": (170.0, 190.0),
                        "bbox": (100, 120, 240, 260),
                    }
                ]

        return snap_url, FakeDetector(), FakePose()

    def test_single_noisy_or_wrong_person_frame_cannot_mark_attendance(self):
        emb_a = l2_normalize(np.eye(1, 512, 0, dtype=np.float32).ravel())
        emb_b = l2_normalize(np.eye(1, 512, 1, dtype=np.float32).ravel())

        pid_a = db.add_person("Student Alpha", roll_no="22CSD10", branch="CSD")
        db.add_embedding(pid_a, emb_a, "straight")
        pid_b = db.add_person("Student Beta", roll_no="22CSE20", branch="CSE")
        db.add_embedding(pid_b, emb_b, "straight")

        self.client.put(
            "/api/settings",
            json={"liveness_required": False, "spoof_shield_enabled": False},
        )
        snap_url, fake_det, fake_pose = self._mock_frame_and_detectors()

        with (
            patch.object(web_app, "_get_detector", return_value=fake_det),
            patch.object(web_app, "_get_pose_estimator", return_value=fake_pose),
            patch.object(
                web_app,
                "get_embedding",
                side_effect=[emb_b, emb_a, emb_a, emb_a],
            ),
        ):
            # Frame 1: single stray wrong-person match (emb_b) MUST NOT mark Student Beta
            r1 = self.client.post(
                "/api/recognize/frame",
                json={"image": snap_url, "session_id": "cons-1"},
            ).get_json()
            self.assertFalse(r1["logged"])
            self.assertFalse(r1["matched"])
            self.assertEqual(r1["faces"][0]["state"], "scanning")
            self.assertNotIn("Student Beta", json.dumps(r1))

            # Frame 2: identity changes to emb_a -> clears emb_b vote buffer, starts at 1/3
            r2 = self.client.post(
                "/api/recognize/frame",
                json={"image": snap_url, "session_id": "cons-1"},
            ).get_json()
            self.assertFalse(r2["logged"])
            self.assertEqual(r2["faces"][0]["state"], "scanning")
            self.assertNotIn("Student Alpha", json.dumps(r2))

            # Frame 3: 2/3 consensus still scanning
            r3 = self.client.post(
                "/api/recognize/frame",
                json={"image": snap_url, "session_id": "cons-1"},
            ).get_json()
            self.assertFalse(r3["logged"])
            self.assertEqual(r3["faces"][0]["state"], "scanning")

            # Frame 4: 3/3 consecutive frames agree on Student Alpha -> confirmed & logged
            r4 = self.client.post(
                "/api/recognize/frame",
                json={"image": snap_url, "session_id": "cons-1"},
            ).get_json()
            self.assertTrue(r4["matched"])
            self.assertTrue(r4["logged"])
            self.assertEqual(r4["faces"][0]["state"], "marked")
            self.assertEqual(r4["faces"][0]["person"]["id"], pid_a)
            self.assertEqual(r4["faces"][0]["person"]["name"], "Student Alpha")

        today = datetime.now().date().isoformat()
        att_rows = db.get_attendance_for_date(today)
        self.assertEqual([r["person_id"] for r in att_rows], [pid_a])

    def test_ambiguous_runner_up_margin_and_centroid_mismatch_rejected(self):
        cache = EmbeddingCache()
        e0 = np.eye(1, 512, 0, dtype=np.float32).ravel()
        e1 = np.eye(1, 512, 1, dtype=np.float32).ravel()
        e2 = np.eye(1, 512, 2, dtype=np.float32).ravel()

        # Two similar student templates separated by small cosine angle
        emb_a = l2_normalize(e0 * 0.90 + e1 * 0.4358899)
        emb_b = l2_normalize(e0 * 0.85 + e2 * 0.5267827)
        # Query almost equidistant (gap ~ 0.05 < 0.09 runner-up margin)
        q_ambig = l2_normalize(e0)

        cache.build_from_records(
            [
                (1, "Twin A", "22CSD01", "CSD", emb_a),
                (2, "Twin B", "22CSD02", "CSD", emb_b),
            ],
            epoch=1,
        )
        res = cache.match(q_ambig, threshold=0.58)
        self.assertFalse(res["matched"])
        self.assertTrue(res["uncertain"])
        self.assertLess(res["margin"], res["margin_needed"])

        # Outlier single pose close to query while centroid is far (> threshold) must be rejected
        pose_outlier = l2_normalize(e0 * 0.80 + e1 * 0.60)  # cos_dist to e0 = 0.20
        pose_far_1 = l2_normalize(e2)  # cos_dist to e0 = 1.00
        pose_far_2 = l2_normalize(np.eye(1, 512, 3, dtype=np.float32).ravel())
        pose_far_3 = l2_normalize(np.eye(1, 512, 4, dtype=np.float32).ravel())
        cache.build_from_records(
            [
                (1, "Outlier Person", "22CSD09", "CSD", pose_outlier),
                (1, "Outlier Person", "22CSD09", "CSD", pose_far_1),
                (1, "Outlier Person", "22CSD09", "CSD", pose_far_2),
                (1, "Outlier Person", "22CSD09", "CSD", pose_far_3),
            ],
            epoch=2,
        )
        res_outlier = cache.match(e0, threshold=0.58)
        self.assertFalse(res_outlier["matched"])
        self.assertLessEqual(res_outlier["pose_distance"], 0.21)
        self.assertGreater(res_outlier["centroid_distance"], 0.58)

        # End-to-end API also refuses to mark attendance across 5 ambiguous frames
        pid_a = db.add_person("Close One", roll_no="22CSD31", branch="CSD")
        db.add_embedding(pid_a, emb_a, "straight")
        pid_b = db.add_person("Close Two", roll_no="22CSD32", branch="CSD")
        db.add_embedding(pid_b, emb_b, "straight")

        self.client.put(
            "/api/settings",
            json={"liveness_required": False, "spoof_shield_enabled": False},
        )
        snap_url, fake_det, fake_pose = self._mock_frame_and_detectors()
        with (
            patch.object(web_app, "_get_detector", return_value=fake_det),
            patch.object(web_app, "_get_pose_estimator", return_value=fake_pose),
            patch.object(web_app, "get_embedding", return_value=q_ambig),
        ):
            for _ in range(5):
                resp = self.client.post(
                    "/api/recognize/frame",
                    json={"image": snap_url, "session_id": "ambig-1"},
                ).get_json()
                self.assertFalse(resp["logged"])
                self.assertFalse(resp["matched"])
                self.assertEqual(resp["faces"][0]["state"], "scanning")
                self.assertEqual(resp["faces"][0]["display_label"], "Hold steady — verifying")

        today = datetime.now().date().isoformat()
        self.assertEqual(db.get_attendance_for_date(today), [])

    def test_pre_recognition_quality_gate_rejects_poor_frames_without_arcface(self):
        frame = np.full((480, 640, 3), 130, dtype=np.uint8)
        sharp_crop = _make_textured_face(180, brightness=135)
        blurry_crop = cv2.GaussianBlur(sharp_crop, (21, 21), 8.0)
        dark_crop = np.full((180, 180, 3), 12, dtype=np.uint8)

        # Direct unit checks on quality gate
        self.assertEqual(
            assess_recognition_quality(frame, sharp_crop, raw_bbox=(10, 10, 58, 58))["reason"],
            "too_small",
        )
        self.assertEqual(
            assess_recognition_quality(
                frame, sharp_crop, raw_bbox=(100, 120, 240, 260), pose=(35.0, 0.0, 0.0)
            )["reason"],
            "pose_extreme",
        )
        self.assertEqual(
            assess_recognition_quality(frame, blurry_crop)["reason"],
            "blurry",
        )
        self.assertEqual(
            assess_recognition_quality(frame, dark_crop)["reason"],
            "too_dark",
        )

        # API route skips ArcFace and emits neutral guidance on blurry frame
        pid = db.add_person("Quality Student", roll_no="22CSD41", branch="CSD")
        db.add_embedding(pid, np.eye(1, 512, 0, dtype=np.float32).ravel(), "straight")
        self.client.put(
            "/api/settings",
            json={"liveness_required": False, "spoof_shield_enabled": False},
        )
        snap_url = _make_jpeg_data_url(frame)

        class BlurryDetector:
            def detect_all(self, img, margin=0.25, max_faces=5):
                return [
                    {
                        "crop": blurry_crop,
                        "bbox": (80, 100, 260, 280),
                        "raw_bbox": (80, 100, 260, 280),
                        "score": 0.99,
                    }
                ]

        class FrontPose:
            def analyze_all(self, img):
                return [
                    {
                        "pose": (1.0, 0.0, 0.0),
                        "yaw": 1.0,
                        "pitch": 0.0,
                        "roll": 0.0,
                        "ear": 0.30,
                        "left_ear": 0.30,
                        "right_ear": 0.30,
                        "center": (170.0, 190.0),
                        "bbox": (80, 100, 260, 280),
                    }
                ]

        # Make frame region inside raw_bbox blurry so frame slice matches blurry_crop
        frame[100:280, 80:260] = blurry_crop
        snap_url = _make_jpeg_data_url(frame)

        with (
            patch.object(web_app, "_get_detector", return_value=BlurryDetector()),
            patch.object(web_app, "_get_pose_estimator", return_value=FrontPose()),
            patch.object(web_app, "get_embedding") as embed_spy,
        ):
            r_blur = self.client.post(
                "/api/recognize/frame",
                json={"image": snap_url, "session_id": "qual-1"},
            ).get_json()
            embed_spy.assert_not_called()
            self.assertEqual(r_blur["faces"][0]["state"], "scanning")
            self.assertEqual(r_blur["faces"][0]["display_label"], "Hold still")
            self.assertFalse(r_blur["faces"][0]["quality_ok"])
            self.assertEqual(r_blur["faces"][0]["quality_reason"], "blurry")

    def test_eye_level_affine_alignment_invariance(self):
        w, h = 400, 400
        upright = np.full((h, w, 3), 180, dtype=np.uint8)
        cv2.ellipse(upright, (200, 200), (70, 95), 0, 0, 360, (140, 170, 210), -1)
        cv2.circle(upright, (165, 180), 10, (25, 25, 25), -1)
        cv2.circle(upright, (235, 180), 10, (25, 25, 25), -1)
        cv2.rectangle(upright, (175, 245), (225, 255), (80, 70, 120), -1)

        lms_up = [(0.5, 0.5)] * 478
        for idx in app_config.LEFT_EYE_LANDMARKS:
            lms_up[idx] = (165.0 / w, 180.0 / h)
        for idx in app_config.RIGHT_EYE_LANDMARKS:
            lms_up[idx] = (235.0 / w, 180.0 / h)

        # Rotate and scale the image by 18 degrees around center
        rot_mat = cv2.getRotationMatrix2D((200.0, 200.0), 18.0, 0.85)
        rotated = cv2.warpAffine(upright, rot_mat, (w, h), borderValue=(180, 180, 180))
        eyes_rot = np.array([[165.0, 180.0, 1.0], [235.0, 180.0, 1.0]]) @ rot_mat.T
        lms_rot = [(0.5, 0.5)] * 478
        for idx in app_config.LEFT_EYE_LANDMARKS:
            lms_rot[idx] = (float(eyes_rot[0, 0]) / w, float(eyes_rot[0, 1]) / h)
        for idx in app_config.RIGHT_EYE_LANDMARKS:
            lms_rot[idx] = (float(eyes_rot[1, 0]) / w, float(eyes_rot[1, 1]) / h)

        crop_up = align_face_crop(upright, landmarks=lms_up, output_size=112)
        crop_rot = align_face_crop(rotated, landmarks=lms_rot, output_size=112)
        self.assertEqual(crop_up.shape, (112, 112, 3))
        self.assertEqual(crop_rot.shape, (112, 112, 3))
        # Eye centers align onto canonical horizontal level -> crops closely match
        mae = float(np.mean(np.abs(crop_up.astype(np.float32) - crop_rot.astype(np.float32))))
        self.assertLess(mae, 6.0)

    def test_bounded_ttl_eviction_liveness_and_spoof_trackers(self):
        lv = LivenessVerifier(track_timeout=4.0, session_ttl=10.0, max_sessions=8, max_tracks_per_session=4)
        for s_idx in range(20):
            tid = lv.match_or_create_track(f"sess-{s_idx}", (50, 50, 180, 180), 800.0, now=float(s_idx))
            lv.update(f"sess-{s_idx}", tid, ear=0.30, yaw=0.0, pitch=0.0, now=float(s_idx))
        self.assertLessEqual(len(lv._sessions), 8)
        lv.prune(now=100.0)
        self.assertEqual(len(lv._sessions), 0)

        sd = MobileScreenSpoofDetector(track_timeout=6.0, max_tracks=5)
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        for idx in range(12):
            sd.evaluate(frame, bbox=(40, 40, 160, 160), session_id="s", track_id=idx, now=float(idx))
        self.assertLessEqual(len(sd._tracks), 5)
        sd.prune(now=100.0)
        self.assertEqual(len(sd._tracks), 0)

    def test_large_dataset_vectorized_matching_under_15ms(self):
        num_students = 2200
        poses_per_student = 5
        dim = 512
        rng = np.random.default_rng(2026)

        base_vecs = rng.standard_normal((num_students, dim), dtype=np.float32)
        base_vecs /= np.linalg.norm(base_vecs, axis=1, keepdims=True)

        records = []
        for idx in range(num_students):
            pid = idx + 1
            base = base_vecs[idx]
            for p_idx in range(poses_per_student):
                jitter = rng.normal(0.0, 0.04, size=dim).astype(np.float32)
                vec = l2_normalize(base + jitter)
                records.append((pid, f"Student {pid}", f"22CS{pid:04d}", "CSE", vec))

        cache = EmbeddingCache()
        cache.build_from_records(records, epoch=1)
        self.assertEqual(cache._matrix.shape, (num_students * poses_per_student, dim))
        self.assertEqual(cache._centroid_matrix.shape, (num_students, dim))
        self.assertEqual(cache._matrix.dtype, np.float32)

        # Warm up BLAS cache once before timing
        target_idx = 1337
        query = l2_normalize(base_vecs[target_idx] + rng.normal(0.0, 0.03, size=dim).astype(np.float32))
        warm_res = cache.match(query, threshold=0.58)
        self.assertTrue(warm_res["matched"])
        self.assertEqual(warm_res["person_id"], target_idx + 1)

        latencies_ms = []
        for q_idx in (0, 250, 777, 1337, 1999, 2199):
            q_vec = l2_normalize(base_vecs[q_idx] + rng.normal(0.0, 0.03, size=dim).astype(np.float32))
            t0 = time.perf_counter()
            res = cache.match(q_vec, threshold=0.58)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            self.assertTrue(res["matched"])
            self.assertEqual(res["person_id"], q_idx + 1)

        mean_ms = float(np.mean(latencies_ms))
        max_ms = float(np.max(latencies_ms))
        self.assertLess(mean_ms, 15.0)
        self.assertLess(max_ms, 15.0)


if __name__ == "__main__":
    unittest.main()
