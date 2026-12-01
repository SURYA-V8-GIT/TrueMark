"""
SQLite storage, safe additive migrations, single-attendance-per-day locking,
settings persistence, branch-filtered analytics, and export helpers for TrueMark.

Schema:
    people(id, name, created_at, member_code [roll_no], department [branch])
    embeddings(id, person_id, vector BLOB, dim INT, pose_label TEXT)
    attendance(id, person_id, date, timestamp, check_out_time, duration_minutes,
               status, confidence, liveness_verified, method)
    settings(key, value)
"""

import csv
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Optional, Sequence

import numpy as np

from .config import (
    ATTENDANCE_DIR,
    CSV_HEADERS,
    DB_PATH as CONFIG_DB_PATH,
    DEFAULT_EXPORT_CSV,
    DEFAULT_SETTINGS,
    LEGACY_DB_PATH,
    LEGACY_EXPORT_CSV,
    VALID_BRANCHES,
    VALID_SPOOF_SENSITIVITIES,
    ensure_directories,
)
from .excel_export import write_attendance_xlsx

# Module-level path reference so tests can safely point `db.DB_PATH` at a temp file.
DB_PATH = CONFIG_DB_PATH

_epoch_lock = threading.Lock()
_attendance_write_lock = threading.Lock()
_migration_lock = threading.Lock()
_cache_epoch = 0

VALID_ATTENDANCE_STATUSES = ("Present", "Late", "Excused")


def get_cache_epoch() -> int:
    """Return a monotonically increasing revision counter for embedding cache invalidation."""
    with _epoch_lock:
        return _cache_epoch


def _bump_cache_epoch() -> int:
    global _cache_epoch
    with _epoch_lock:
        _cache_epoch += 1
        return _cache_epoch


def migrate_legacy_files(
    legacy_db: Path = LEGACY_DB_PATH,
    target_db: Path = CONFIG_DB_PATH,
    legacy_csv: Path = LEGACY_EXPORT_CSV,
    target_csv: Path = DEFAULT_EXPORT_CSV,
) -> bool:
    """
    One-time safe rename of a legacy pre-TrueMark SQLite database (flushing any
    WAL journal cleanly) and default CSV file into `data/truemark.db` and
    `data/attendance/truemark_attendance.csv` without losing existing rows.
    """
    migrated = False
    with _migration_lock:
        if legacy_db.exists() and not target_db.exists():
            target_db.parent.mkdir(parents=True, exist_ok=True)
            # Flush any pending WAL frames into the main DB file before renaming
            try:
                tmp_conn = sqlite3.connect(legacy_db, timeout=10.0)
                tmp_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                tmp_conn.close()
            except sqlite3.Error:
                pass

            shutil.move(str(legacy_db), str(target_db))
            for suffix in ("-wal", "-shm"):
                comp_src = Path(f"{legacy_db}{suffix}")
                comp_dst = Path(f"{target_db}{suffix}")
                if comp_src.exists():
                    if not comp_dst.exists() and comp_src.stat().st_size > 0:
                        shutil.move(str(comp_src), str(comp_dst))
                    else:
                        comp_src.unlink(missing_ok=True)
            migrated = True

        if legacy_csv.exists() and not target_csv.exists():
            target_csv.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(legacy_csv), str(target_csv))
            migrated = True

    return migrated


def get_connection() -> sqlite3.Connection:
    """Open a SQLite connection with WAL mode, normal sync, and foreign keys enabled."""
    if DB_PATH == CONFIG_DB_PATH:
        ensure_directories()
        if not DB_PATH.exists() and LEGACY_DB_PATH.exists():
            migrate_legacy_files()
    else:
        Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.execute("PRAGMA busy_timeout = 15000;")
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def ensure_empty_export_header() -> None:
    """Ensure the default attendance export CSV exists with clean `CSV_HEADERS`."""
    ensure_directories()
    should_write = not DEFAULT_EXPORT_CSV.exists()
    if not should_write:
        try:
            lines = DEFAULT_EXPORT_CSV.read_text(encoding="utf-8-sig").splitlines()
            if len(lines) <= 1 and (not lines or lines[0].strip() != ",".join(CSV_HEADERS)):
                should_write = True
        except OSError:
            should_write = True
    if should_write:
        with DEFAULT_EXPORT_CSV.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_HEADERS)


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row[1] for row in rows}


def _add_column_if_missing(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_def: str,
) -> None:
    if column_name not in _table_columns(conn, table_name):
        conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def}")


def _seed_default_settings(conn: sqlite3.Connection) -> None:
    for key, val in DEFAULT_SETTINGS.items():
        if isinstance(val, bool):
            raw = "true" if val else "false"
        else:
            raw = str(val)
        conn.execute(
            "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
            (key, raw),
        )


def init_db() -> None:
    """
    Initialize database tables, apply safe additive migrations, deduplicate any
    same-day attendance rows, enforce unique indexes, and seed default settings.
    """
    if DB_PATH == CONFIG_DB_PATH:
        migrate_legacy_files()
        ensure_empty_export_header()
    conn = get_connection()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS people (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                vector BLOB NOT NULL,
                dim INTEGER NOT NULL,
                pose_label TEXT,
                FOREIGN KEY (person_id) REFERENCES people(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (person_id) REFERENCES people(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS spoof_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                spoof_score REAL NOT NULL,
                triggers TEXT NOT NULL,
                sensitivity TEXT NOT NULL,
                mode TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_spoof_logs_date ON spoof_logs(date);
            """
        )

        # Additive migrations guarded by PRAGMA table_info
        _add_column_if_missing(conn, "people", "member_code", "TEXT NOT NULL DEFAULT ''")
        _add_column_if_missing(conn, "people", "department", "TEXT NOT NULL DEFAULT ''")

        _add_column_if_missing(conn, "attendance", "date", "TEXT")
        _add_column_if_missing(conn, "attendance", "check_out_time", "TEXT")
        _add_column_if_missing(conn, "attendance", "duration_minutes", "REAL")
        _add_column_if_missing(conn, "attendance", "status", "TEXT NOT NULL DEFAULT 'Present'")
        _add_column_if_missing(conn, "attendance", "confidence", "REAL")
        _add_column_if_missing(
            conn, "attendance", "liveness_verified", "INTEGER NOT NULL DEFAULT 0"
        )
        _add_column_if_missing(conn, "attendance", "method", "TEXT NOT NULL DEFAULT 'face'")
        _add_column_if_missing(conn, "attendance", "original_status", "TEXT")
        _add_column_if_missing(conn, "attendance", "override_reason", "TEXT NOT NULL DEFAULT ''")
        _add_column_if_missing(conn, "attendance", "updated_at", "TEXT")

        # Backfill date column for legacy rows and deduplicate keeping earliest entry
        conn.execute(
            """
            UPDATE attendance
            SET date = COALESCE(NULLIF(date(timestamp), ''), substr(timestamp, 1, 10))
            WHERE date IS NULL OR date = ''
            """
        )
        conn.execute(
            """
            DELETE FROM attendance
            WHERE id IN (
                SELECT a.id
                FROM attendance a
                WHERE EXISTS (
                    SELECT 1 FROM attendance b
                    WHERE b.person_id = a.person_id
                      AND b.date = a.date
                      AND (
                          b.timestamp < a.timestamp
                          OR (b.timestamp = a.timestamp AND b.id < a.id)
                      )
                )
            )
            """
        )

        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_attendance_unique_day "
            "ON attendance(person_id, date)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_attendance_date_person "
            "ON attendance(date, person_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_embeddings_person_id "
            "ON embeddings(person_id)"
        )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_people_roll_no "
            "ON people(UPPER(member_code)) WHERE member_code != ''"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_people_branch ON people(department)"
        )

        _seed_default_settings(conn)

        # Safely migrate untouched legacy 09:30 + 15m grace default to exact 09:30 cutoff
        ws_row = conn.execute(
            "SELECT value FROM settings WHERE key = 'work_start_time'"
        ).fetchone()
        lg_row = conn.execute(
            "SELECT value FROM settings WHERE key = 'late_grace_minutes'"
        ).fetchone()
        if ws_row and lg_row and ws_row[0] == "09:30" and str(lg_row[0]).strip() == "15":
            conn.execute(
                "UPDATE settings SET value = '0' WHERE key = 'late_grace_minutes'"
            )

        # One-time calibration of untouched legacy 0.68 recognition threshold to strict 0.58
        cal_row = conn.execute(
            "SELECT value FROM settings WHERE key = 'recognition_v2_calibrated'"
        ).fetchone()
        if not cal_row:
            rt_row = conn.execute(
                "SELECT value FROM settings WHERE key = 'recognition_threshold'"
            ).fetchone()
            if rt_row and str(rt_row[0]).strip() in ("0.68", "0.680"):
                conn.execute(
                    "UPDATE settings SET value = '0.58' WHERE key = 'recognition_threshold'"
                )
            conn.execute(
                "INSERT OR REPLACE INTO settings (key, value) VALUES ('recognition_v2_calibrated', '1')"
            )

        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def _parse_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def get_settings() -> dict:
    """Return all persisted application settings merged with defaults."""
    conn = get_connection()
    try:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
    except sqlite3.OperationalError:
        conn.close()
        init_db()
        conn = get_connection()
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
    finally:
        conn.close()

    raw = {k: v for k, v in rows}
    return {
        "work_start_time": raw.get("work_start_time", DEFAULT_SETTINGS["work_start_time"]),
        "late_grace_minutes": int(
            float(raw.get("late_grace_minutes", DEFAULT_SETTINGS["late_grace_minutes"]))
        ),
        "checkout_cooldown_seconds": int(
            float(
                raw.get(
                    "checkout_cooldown_seconds",
                    DEFAULT_SETTINGS["checkout_cooldown_seconds"],
                )
            )
        ),
        "checkout_enabled": _parse_bool(
            raw.get("checkout_enabled", DEFAULT_SETTINGS["checkout_enabled"])
        ),
        "recognition_threshold": round(
            float(
                raw.get("recognition_threshold", DEFAULT_SETTINGS["recognition_threshold"])
            ),
            3,
        ),
        "liveness_required": _parse_bool(
            raw.get("liveness_required", DEFAULT_SETTINGS["liveness_required"])
        ),
        "spoof_shield_enabled": _parse_bool(
            raw.get("spoof_shield_enabled", DEFAULT_SETTINGS["spoof_shield_enabled"])
        ),
        "spoof_sensitivity": (
            raw.get("spoof_sensitivity", DEFAULT_SETTINGS["spoof_sensitivity"]).strip().lower()
            if raw.get("spoof_sensitivity", DEFAULT_SETTINGS["spoof_sensitivity"]).strip().lower()
            in VALID_SPOOF_SENSITIVITIES
            else DEFAULT_SETTINGS["spoof_sensitivity"]
        ),
    }


def update_settings(updates: dict) -> dict:
    """Validate and persist one or more configuration keys into SQLite `settings`."""
    current = get_settings()
    to_save: dict[str, str] = {}

    if "work_start_time" in updates and updates["work_start_time"] is not None:
        raw_time = str(updates["work_start_time"]).strip()
        try:
            parsed = datetime.strptime(raw_time, "%H:%M")
            to_save["work_start_time"] = parsed.strftime("%H:%M")
        except ValueError as exc:
            raise ValueError("work_start_time must use HH:MM 24-hour format.") from exc

    if "late_grace_minutes" in updates and updates["late_grace_minutes"] is not None:
        grace = int(updates["late_grace_minutes"])
        if grace < 0 or grace > 360:
            raise ValueError("late_grace_minutes must be between 0 and 360.")
        to_save["late_grace_minutes"] = str(grace)

    if (
        "checkout_cooldown_seconds" in updates
        and updates["checkout_cooldown_seconds"] is not None
    ):
        cooldown = int(updates["checkout_cooldown_seconds"])
        if cooldown < 5 or cooldown > 86400:
            raise ValueError("checkout_cooldown_seconds must be between 5 and 86400.")
        to_save["checkout_cooldown_seconds"] = str(cooldown)

    if "checkout_enabled" in updates and updates["checkout_enabled"] is not None:
        to_save["checkout_enabled"] = (
            "true" if _parse_bool(updates["checkout_enabled"]) else "false"
        )

    if (
        "recognition_threshold" in updates
        and updates["recognition_threshold"] is not None
    ):
        thresh = float(updates["recognition_threshold"])
        if thresh < 0.25 or thresh > 1.20:
            raise ValueError("recognition_threshold must be between 0.25 and 1.20.")
        to_save["recognition_threshold"] = f"{thresh:.3f}"

    if "liveness_required" in updates and updates["liveness_required"] is not None:
        to_save["liveness_required"] = (
            "true" if _parse_bool(updates["liveness_required"]) else "false"
        )

    if "spoof_shield_enabled" in updates and updates["spoof_shield_enabled"] is not None:
        to_save["spoof_shield_enabled"] = (
            "true" if _parse_bool(updates["spoof_shield_enabled"]) else "false"
        )

    if "spoof_sensitivity" in updates and updates["spoof_sensitivity"] is not None:
        sens = str(updates["spoof_sensitivity"]).strip().lower()
        if sens not in VALID_SPOOF_SENSITIVITIES:
            raise ValueError(
                f"spoof_sensitivity must be one of {', '.join(VALID_SPOOF_SENSITIVITIES)}."
            )
        to_save["spoof_sensitivity"] = sens

    if to_save:
        conn = get_connection()
        try:
            for key, val in to_save.items():
                conn.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, val),
                )
            conn.commit()
        finally:
            conn.close()

    return get_settings() if to_save else current


# ---------------------------------------------------------------------------
# People & Embeddings
# ---------------------------------------------------------------------------


def normalize_roll_no(raw: Optional[str]) -> str:
    """Trim and normalize a student Roll No to uppercase."""
    return (raw or "").strip().upper()


def normalize_branch(raw: Optional[str]) -> str:
    """Trim and normalize a student branch code to uppercase."""
    return (raw or "").strip().upper()


def _clean_branch_filter(branch: Optional[str]) -> Optional[str]:
    if not branch:
        return None
    clean = branch.strip().upper()
    if clean in ("", "ALL"):
        return None
    return clean


def add_person(
    name: str,
    member_code: str = "",
    department: str = "",
    roll_no: Optional[str] = None,
    branch: Optional[str] = None,
    require_student_fields: bool = False,
) -> int:
    """
    Insert a student/member if missing and return their numeric id.
    `roll_no` syncs to `member_code` (uppercased) and `branch` syncs to `department`.
    Rejects duplicate Roll Nos across distinct members with `ValueError`.
    """
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Name is required.")

    clean_roll = normalize_roll_no(roll_no if roll_no is not None else member_code)
    clean_branch = normalize_branch(branch if branch is not None else department)

    if require_student_fields:
        if not clean_roll:
            raise ValueError("Roll No is required.")
        if clean_branch not in VALID_BRANCHES:
            raise ValueError(f"Branch must be one of {', '.join(VALID_BRANCHES)}.")
    elif clean_branch and clean_branch not in VALID_BRANCHES:
        raise ValueError(f"Branch must be one of {', '.join(VALID_BRANCHES)}.")

    conn = get_connection()
    try:
        cur = conn.cursor()

        if clean_roll:
            clash = cur.execute(
                "SELECT id, name FROM people WHERE UPPER(member_code) = ? AND member_code != ''",
                (clean_roll,),
            ).fetchone()
            if clash and clash[1].lower() != clean_name.lower():
                raise ValueError(
                    f"Roll No '{clean_roll}' is already assigned to {clash[1]}."
                )

        existing = cur.execute(
            "SELECT id, name, member_code, department FROM people WHERE name = ?",
            (clean_name,),
        ).fetchone()

        if existing:
            person_id, _ex_name, ex_code, ex_dept = existing
            if clean_roll and ex_code and ex_code.upper() != clean_roll:
                raise ValueError(
                    f"Member '{clean_name}' is already enrolled with Roll No '{ex_code}'."
                )
            new_code = clean_roll or ex_code
            new_dept = clean_branch or ex_dept
            if new_code != ex_code or new_dept != ex_dept:
                cur.execute(
                    "UPDATE people SET member_code = ?, department = ? WHERE id = ?",
                    (new_code, new_dept, person_id),
                )
                conn.commit()
                _bump_cache_epoch()
            return person_id

        cur.execute(
            "INSERT INTO people (name, created_at, member_code, department) "
            "VALUES (?, ?, ?, ?)",
            (clean_name, datetime.now().isoformat(), clean_roll, clean_branch),
        )
        person_id = cur.lastrowid
        conn.commit()
        _bump_cache_epoch()
        return person_id
    finally:
        conn.close()


def _normalize_float32_vec(vector: np.ndarray) -> np.ndarray:
    vec = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = (vec / norm).astype(np.float32)
    return vec


def add_embedding(person_id: int, vector: np.ndarray, pose_label: str = "") -> None:
    """Store an L2-normalized float32 face embedding vector for an enrolled person."""
    vec = _normalize_float32_vec(vector)
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO embeddings (person_id, vector, dim, pose_label) VALUES (?, ?, ?, ?)",
            (person_id, vec.tobytes(), vec.shape[0], pose_label),
        )
        conn.commit()
        _bump_cache_epoch()
    finally:
        conn.close()


def replace_person_embeddings(
    person_id: int, vector: np.ndarray, pose_label: str = ""
) -> None:
    """
    Atomically replace all existing embeddings for `person_id` with a fresh
    L2-normalized embedding inside a single SQLite transaction, then bump cache epoch.
    """
    vec = _normalize_float32_vec(vector)
    conn = get_connection()
    try:
        with conn:
            conn.execute("DELETE FROM embeddings WHERE person_id = ?", (person_id,))
            conn.execute(
                "INSERT INTO embeddings (person_id, vector, dim, pose_label) VALUES (?, ?, ?, ?)",
                (person_id, vec.tobytes(), vec.shape[0], pose_label),
            )
        _bump_cache_epoch()
    finally:
        conn.close()


def count_person_embeddings(person_id: int) -> int:
    """Return total stored embeddings for `person_id` via indexed lookup."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM embeddings WHERE person_id = ?",
            (person_id,),
        ).fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def get_all_embeddings():
    """Return a list of (person_id, name, np.ndarray) for every stored embedding."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT e.person_id, p.name, e.vector, e.dim
            FROM embeddings e
            JOIN people p ON e.person_id = p.id
            """
        )
        rows = cur.fetchall()
    finally:
        conn.close()

    result = []
    for person_id, name, blob, dim in rows:
        vec = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
        result.append((person_id, name, vec))
    return result


def get_all_embeddings_with_meta():
    """Return [(person_id, name, roll_no, branch, np.ndarray), ...] for cache."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT e.person_id, p.name, p.member_code, p.department, e.vector, e.dim
            FROM embeddings e
            JOIN people p ON e.person_id = p.id
            """
        )
        rows = cur.fetchall()
    finally:
        conn.close()

    result = []
    for person_id, name, member_code, department, blob, dim in rows:
        vec = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
        result.append((person_id, name, member_code or "", department or "", vec))
    return result


def get_person_by_name(name: str):
    """Return (id, name) for an exact name match, or None."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT id, name FROM people WHERE name = ?", (name,))
        return cur.fetchone()
    finally:
        conn.close()


def get_person_by_id(person_id: int) -> Optional[dict]:
    """Return `{id, name, roll_no, branch}` for `person_id`, or None."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT id, name, member_code, department FROM people WHERE id = ?",
            (person_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "id": row[0],
            "name": row[1],
            "roll_no": row[2] or "",
            "branch": row[3] or "",
            "member_code": row[2] or "",
            "department": row[3] or "",
        }
    finally:
        conn.close()


def rename_person(old_name: str, new_name: str) -> bool:
    """Rename an enrolled person while preserving embeddings and attendance history."""
    ok, _ = update_person(old_name, new_name=new_name)
    return ok


def update_person_by_id(
    person_id: int,
    name: Optional[str] = None,
    roll_no: Optional[str] = None,
    branch: Optional[str] = None,
) -> tuple[bool, str]:
    """Update an enrolled member's name, roll_no, and branch by numeric id."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        row = cur.execute(
            "SELECT id, name, member_code, department FROM people WHERE id = ?",
            (person_id,),
        ).fetchone()
        if not row:
            return False, "Member not found."

        _pid, cur_name, cur_roll, cur_branch = row
        target_name = cur_name if name is None else name.strip()
        if not target_name:
            return False, "Name cannot be empty."

        target_roll = cur_roll if roll_no is None else normalize_roll_no(roll_no)
        if not target_roll:
            return False, "Roll No is required."

        target_branch = cur_branch if branch is None else normalize_branch(branch)
        if target_branch not in VALID_BRANCHES:
            return False, f"Branch must be one of {', '.join(VALID_BRANCHES)}."

        if target_name != cur_name:
            clash_name = cur.execute(
                "SELECT id FROM people WHERE name = ? AND id != ?",
                (target_name, person_id),
            ).fetchone()
            if clash_name:
                return False, "That name is already taken."

        clash_roll = cur.execute(
            "SELECT id, name FROM people WHERE UPPER(member_code) = ? AND member_code != '' AND id != ?",
            (target_roll, person_id),
        ).fetchone()
        if clash_roll:
            return False, f"Roll No '{target_roll}' is already assigned to {clash_roll[1]}."

        cur.execute(
            "UPDATE people SET name = ?, member_code = ?, department = ? WHERE id = ?",
            (target_name, target_roll, target_branch, person_id),
        )
        conn.commit()
        _bump_cache_epoch()
        return True, ""
    finally:
        conn.close()


def update_person(
    old_name: str,
    new_name: Optional[str] = None,
    member_code: Optional[str] = None,
    department: Optional[str] = None,
    roll_no: Optional[str] = None,
    branch: Optional[str] = None,
) -> tuple[bool, str]:
    """Update an enrolled member's name, roll_no/member_code, and/or branch/department."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        row = cur.execute(
            "SELECT id, name, member_code, department FROM people WHERE name = ?",
            (old_name,),
        ).fetchone()
        if not row:
            return False, "Member not found."

        person_id, cur_name, cur_code, cur_dept = row
        target_name = cur_name if new_name is None else new_name.strip()
        if not target_name:
            return False, "Name cannot be empty."

        if target_name != cur_name:
            clash = cur.execute(
                "SELECT id FROM people WHERE name = ? AND id != ?",
                (target_name, person_id),
            ).fetchone()
            if clash:
                return False, "That name is already taken."

        raw_code = roll_no if roll_no is not None else member_code
        target_code = cur_code if raw_code is None else normalize_roll_no(raw_code)
        if target_code:
            clash_roll = cur.execute(
                "SELECT id, name FROM people WHERE UPPER(member_code) = ? AND member_code != '' AND id != ?",
                (target_code, person_id),
            ).fetchone()
            if clash_roll:
                return False, f"Roll No '{target_code}' is already assigned to {clash_roll[1]}."

        raw_dept = branch if branch is not None else department
        target_dept = cur_dept if raw_dept is None else normalize_branch(raw_dept)
        if target_dept and target_dept not in VALID_BRANCHES:
            return False, f"Branch must be one of {', '.join(VALID_BRANCHES)}."

        cur.execute(
            "UPDATE people SET name = ?, member_code = ?, department = ? WHERE id = ?",
            (target_name, target_code, target_dept, person_id),
        )
        conn.commit()
        _bump_cache_epoch()
        return True, ""
    finally:
        conn.close()


def delete_person(name: str) -> bool:
    """Delete a person and cascade-remove their embeddings and attendance records."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM people WHERE name = ?", (name,))
        deleted = cur.rowcount > 0
        conn.commit()
        if deleted:
            _bump_cache_epoch()
        return deleted
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Single-Attendance-Per-Day State Machine & Manual Overrides
# ---------------------------------------------------------------------------


def _compute_arrival_status(now: datetime, work_start_time: str, grace_minutes: int) -> str:
    try:
        t = datetime.strptime(work_start_time, "%H:%M").time()
    except ValueError:
        t = datetime.strptime("09:30", "%H:%M").time()
    cutoff = datetime.combine(now.date(), t) + timedelta(minutes=int(grace_minutes))
    return "Late" if now.replace(microsecond=0) > cutoff else "Present"


def _format_hhmm(iso_ts: str) -> str:
    try:
        return datetime.fromisoformat(iso_ts).strftime("%H:%M")
    except ValueError:
        return iso_ts[11:16] if len(iso_ts) >= 16 else iso_ts


def process_attendance_scan(
    person_id: int,
    confidence: Optional[float] = None,
    liveness_verified: bool = False,
    method: str = "face",
    now: Optional[datetime] = None,
) -> dict:
    """
    Thread-safe attendance recording protected by `_attendance_write_lock` and
    SQLite unique index `idx_attendance_unique_day(person_id, date)`.

    With default `checkout_enabled=False`, guarantees strict once-per-day
    attendance (`state = "marked"` on first scan, `"already_marked"` thereafter).
    """
    current_dt = now or datetime.now()
    today_iso = current_dt.date().isoformat()
    settings = get_settings()
    checkout_enabled = bool(settings["checkout_enabled"])

    with _attendance_write_lock:
        conn = get_connection()
        try:
            cur = conn.cursor()
            status = _compute_arrival_status(
                current_dt,
                settings["work_start_time"],
                settings["late_grace_minutes"],
            )

            try:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO attendance
                        (person_id, date, timestamp, check_out_time, duration_minutes,
                         status, confidence, liveness_verified, method)
                    VALUES (?, ?, ?, NULL, NULL, ?, ?, ?, ?)
                    """,
                    (
                        person_id,
                        today_iso,
                        current_dt.isoformat(),
                        status,
                        confidence,
                        1 if liveness_verified else 0,
                        method,
                    ),
                )
                inserted = cur.rowcount == 1
                conn.commit()
            except sqlite3.IntegrityError:
                inserted = False

            if inserted:
                return {
                    "record_id": cur.lastrowid,
                    "state": "marked",
                    "action": "marked",
                    "logged": True,
                    "status": status,
                    "marked_at": current_dt.isoformat(),
                    "marked_time": current_dt.strftime("%H:%M"),
                    "check_in_time": current_dt.isoformat(),
                    "check_out_time": None,
                    "duration_minutes": None,
                    "cooldown_remaining": (
                        settings["checkout_cooldown_seconds"] if checkout_enabled else 0
                    ),
                }

            row = cur.execute(
                """
                SELECT id, timestamp, check_out_time, duration_minutes, status, method
                FROM attendance
                WHERE person_id = ? AND date = ?
                LIMIT 1
                """,
                (person_id, today_iso),
            ).fetchone()

            if row is None:  # pragma: no cover - defensive fallback
                return {
                    "record_id": None,
                    "state": "already_marked",
                    "action": "already_marked",
                    "logged": False,
                    "status": "Present",
                    "marked_at": current_dt.isoformat(),
                    "marked_time": current_dt.strftime("%H:%M"),
                    "check_in_time": current_dt.isoformat(),
                    "check_out_time": None,
                    "duration_minutes": None,
                    "cooldown_remaining": 0,
                }

            rec_id, ts_str, check_out_str, duration_mins, existing_status, _existing_method = row
            marked_hhmm = _format_hhmm(ts_str)

            # Strict once-per-day default: never duplicate or modify existing row
            if not checkout_enabled:
                return {
                    "record_id": rec_id,
                    "state": "already_marked",
                    "action": "already_marked",
                    "logged": False,
                    "status": existing_status or "Present",
                    "marked_at": ts_str,
                    "marked_time": marked_hhmm,
                    "check_in_time": ts_str,
                    "check_out_time": check_out_str,
                    "duration_minutes": duration_mins,
                    "cooldown_remaining": 0,
                }

            # Optional Check-Out flow when explicitly enabled in Settings
            if check_out_str is not None:
                return {
                    "record_id": rec_id,
                    "state": "already_marked",
                    "action": "already_checked_out",
                    "logged": False,
                    "status": existing_status or "Present",
                    "marked_at": ts_str,
                    "marked_time": marked_hhmm,
                    "check_in_time": ts_str,
                    "check_out_time": check_out_str,
                    "duration_minutes": duration_mins,
                    "cooldown_remaining": 0,
                }

            first_seen = datetime.fromisoformat(ts_str)
            elapsed = (current_dt - first_seen).total_seconds()
            cooldown = settings["checkout_cooldown_seconds"]

            if elapsed < cooldown:
                return {
                    "record_id": rec_id,
                    "state": "already_marked",
                    "action": "already_marked",
                    "logged": False,
                    "status": existing_status or "Present",
                    "marked_at": ts_str,
                    "marked_time": marked_hhmm,
                    "check_in_time": ts_str,
                    "check_out_time": None,
                    "duration_minutes": None,
                    "cooldown_remaining": max(1, int(math.ceil(cooldown - elapsed))),
                }

            duration = round(max(0.0, elapsed) / 60.0, 1)
            cur.execute(
                """
                UPDATE attendance
                SET check_out_time = ?, duration_minutes = ?
                WHERE id = ?
                """,
                (current_dt.isoformat(), duration, rec_id),
            )
            conn.commit()
            return {
                "record_id": rec_id,
                "state": "checked_out",
                "action": "checked_out",
                "logged": True,
                "status": existing_status or "Present",
                "marked_at": current_dt.isoformat(),
                "marked_time": current_dt.strftime("%H:%M"),
                "check_in_time": ts_str,
                "check_out_time": current_dt.isoformat(),
                "duration_minutes": duration,
                "cooldown_remaining": 0,
            }
        finally:
            conn.close()


def log_attendance(person_id: int, dedupe_minutes: int = 5) -> bool:
    """Backwards-compatible boolean helper delegating to `process_attendance_scan`."""
    _ = dedupe_minutes
    result = process_attendance_scan(person_id)
    return bool(result.get("logged"))


def record_manual_attendance(
    person_id: Optional[int] = None,
    name: Optional[str] = None,
    date_str: Optional[str] = None,
    status: str = "Present",
    override_reason: str = "",
) -> Optional[dict]:
    """
    Manually mark an enrolled member Present, Late, or Excused for `date_str`
    with `method='manual'`, protected by `_attendance_write_lock`.
    """
    if status not in VALID_ATTENDANCE_STATUSES:
        raise ValueError(f"status must be one of {VALID_ATTENDANCE_STATUSES}")

    clean_reason = (override_reason or "").strip()
    target_date = date_str or datetime.now().date().isoformat()
    today_iso = datetime.now().date().isoformat()
    if target_date == today_iso:
        ts_dt = datetime.now()
    else:
        ts_dt = datetime.fromisoformat(f"{target_date}T09:30:00")

    with _attendance_write_lock:
        conn = get_connection()
        try:
            cur = conn.cursor()
            if person_id is None and name is not None:
                person_row = cur.execute(
                    "SELECT id, name, member_code, department FROM people WHERE name = ?",
                    (name.strip(),),
                ).fetchone()
            elif person_id is not None:
                person_row = cur.execute(
                    "SELECT id, name, member_code, department FROM people WHERE id = ?",
                    (person_id,),
                ).fetchone()
            else:
                return None

            if not person_row:
                return None

            pid, pname, pcode, pdept = person_row
            existing = cur.execute(
                """
                SELECT id, timestamp, status, original_status
                FROM attendance
                WHERE person_id = ? AND date = ?
                LIMIT 1
                """,
                (pid, target_date),
            ).fetchone()

            now_iso = datetime.now().isoformat()
            if existing:
                rec_id, existing_ts, cur_status, cur_original = existing
                orig = cur_original if cur_original else cur_status
                cur.execute(
                    """
                    UPDATE attendance
                    SET status = ?, original_status = ?, override_reason = ?,
                        updated_at = ?, method = 'manual', liveness_verified = 0
                    WHERE id = ?
                    """,
                    (status, orig, clean_reason, now_iso, rec_id),
                )
                conn.commit()
                return {
                    "id": rec_id,
                    "person_id": pid,
                    "name": pname,
                    "roll_no": pcode or "",
                    "branch": pdept or "",
                    "timestamp": existing_ts,
                    "status": status,
                    "original_status": orig,
                    "override_reason": clean_reason,
                    "updated_at": now_iso,
                    "method": "manual",
                }

            cur.execute(
                """
                INSERT OR IGNORE INTO attendance
                    (person_id, date, timestamp, check_out_time, duration_minutes,
                     status, confidence, liveness_verified, method,
                     original_status, override_reason, updated_at)
                VALUES (?, ?, ?, NULL, NULL, ?, NULL, 0, 'manual', NULL, ?, ?)
                """,
                (
                    pid,
                    target_date,
                    ts_dt.isoformat(),
                    status,
                    clean_reason,
                    now_iso if clean_reason else None,
                ),
            )
            conn.commit()
            return {
                "id": cur.lastrowid,
                "person_id": pid,
                "name": pname,
                "roll_no": pcode or "",
                "branch": pdept or "",
                "timestamp": ts_dt.isoformat(),
                "status": status,
                "original_status": None,
                "override_reason": clean_reason,
                "updated_at": now_iso if clean_reason else None,
                "method": "manual",
            }
        finally:
            conn.close()


def update_attendance_record(
    record_id: int,
    status: str,
    override_reason: Optional[str] = None,
) -> Optional[dict]:
    """
    Update an attendance entry's status (`Present` | `Late` | `Excused`) and
    record `override_reason`, preserving `original_status` on the first override.
    """
    if status not in VALID_ATTENDANCE_STATUSES:
        raise ValueError(f"status must be one of {VALID_ATTENDANCE_STATUSES}")
    clean_reason = (override_reason or "").strip()
    now_iso = datetime.now().isoformat()

    with _attendance_write_lock:
        conn = get_connection()
        try:
            cur = conn.cursor()
            row = cur.execute(
                "SELECT id, status, original_status FROM attendance WHERE id = ?",
                (record_id,),
            ).fetchone()
            if not row:
                return None

            _rid, cur_status, cur_original = row
            preserved_original = cur_original if cur_original else cur_status

            cur.execute(
                """
                UPDATE attendance
                SET status = ?, original_status = ?, override_reason = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, preserved_original, clean_reason, now_iso, record_id),
            )
            conn.commit()
            updated_row = cur.execute(
                """
                SELECT a.id, a.person_id, p.name, p.member_code, p.department,
                       a.timestamp, a.check_out_time, a.duration_minutes,
                       a.status, a.confidence, a.liveness_verified, a.method,
                       a.original_status, a.override_reason, a.updated_at
                FROM attendance a
                JOIN people p ON a.person_id = p.id
                WHERE a.id = ?
                """,
                (record_id,),
            ).fetchone()
            return _row_to_attendance_dict(updated_row) if updated_row else None
        finally:
            conn.close()


def delete_attendance_record(record_id: int) -> bool:
    """Delete a single attendance entry by primary key id."""
    with _attendance_write_lock:
        conn = get_connection()
        try:
            cur = conn.cursor()
            cur.execute("DELETE FROM attendance WHERE id = ?", (record_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Queries & Branch-Filtered Analytics (100% real SQLite data)
# ---------------------------------------------------------------------------


def get_today_attendance():
    """Return [(name, timestamp), ...] for today's local date, oldest first."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT p.name, a.timestamp
            FROM attendance a
            JOIN people p ON a.person_id = p.id
            WHERE a.date = date('now', 'localtime')
            ORDER BY a.timestamp
            """
        )
        return cur.fetchall()
    finally:
        conn.close()


def count_people(branch: Optional[str] = None) -> int:
    """Return total enrolled members, optionally filtered by branch."""
    bf = _clean_branch_filter(branch)
    conn = get_connection()
    try:
        if bf:
            return conn.execute(
                "SELECT COUNT(*) FROM people WHERE UPPER(department) = ?", (bf,)
            ).fetchone()[0]
        return conn.execute("SELECT COUNT(*) FROM people").fetchone()[0]
    finally:
        conn.close()


def count_attendance_on(date_str: str, branch: Optional[str] = None) -> int:
    """Count distinct people logged as Present or Late on `date_str` (YYYY-MM-DD)."""
    bf = _clean_branch_filter(branch)
    conn = get_connection()
    try:
        if bf:
            return conn.execute(
                """
                SELECT COUNT(DISTINCT a.person_id)
                FROM attendance a
                JOIN people p ON a.person_id = p.id
                WHERE a.date = date(?)
                  AND a.status IN ('Present', 'Late')
                  AND UPPER(p.department) = ?
                """,
                (date_str, bf),
            ).fetchone()[0]
        return conn.execute(
            """
            SELECT COUNT(DISTINCT person_id)
            FROM attendance
            WHERE date = date(?)
              AND status IN ('Present', 'Late')
            """,
            (date_str,),
        ).fetchone()[0]
    finally:
        conn.close()


def get_last_scan_timestamp(branch: Optional[str] = None) -> Optional[str]:
    """Return the ISO timestamp of the most recent check-in or check-out event."""
    bf = _clean_branch_filter(branch)
    conn = get_connection()
    try:
        if bf:
            row = conn.execute(
                """
                SELECT MAX(
                    CASE
                        WHEN a.check_out_time IS NOT NULL AND a.check_out_time > a.timestamp
                        THEN a.check_out_time
                        ELSE a.timestamp
                    END
                )
                FROM attendance a
                JOIN people p ON a.person_id = p.id
                WHERE UPPER(p.department) = ?
                """,
                (bf,),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT MAX(
                    CASE
                        WHEN check_out_time IS NOT NULL AND check_out_time > timestamp
                        THEN check_out_time
                        ELSE timestamp
                    END
                )
                FROM attendance
                """
            ).fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def get_branch_breakdown(date_str: Optional[str] = None) -> list[dict]:
    """
    Compute real per-branch attendance summary (`branch`, `enrolled`, `present`,
    `late`, `excused`, `absent`) across `VALID_BRANCHES` from SQLite.
    """
    target = date_str or datetime.now().date().isoformat()
    conn = get_connection()
    try:
        people_rows = conn.execute(
            "SELECT id, UPPER(department) FROM people"
        ).fetchall()
        att_rows = conn.execute(
            """
            SELECT a.person_id, a.status, UPPER(p.department)
            FROM attendance a
            JOIN people p ON a.person_id = p.id
            WHERE a.date = date(?)
            """,
            (target,),
        ).fetchall()
    finally:
        conn.close()

    enrolled_by_branch = {b: 0 for b in VALID_BRANCHES}
    for _pid, dept in people_rows:
        if dept in enrolled_by_branch:
            enrolled_by_branch[dept] += 1

    present_by_branch = {b: 0 for b in VALID_BRANCHES}
    late_by_branch = {b: 0 for b in VALID_BRANCHES}
    excused_by_branch = {b: 0 for b in VALID_BRANCHES}
    seen_by_branch = {b: 0 for b in VALID_BRANCHES}

    for _pid, status, dept in att_rows:
        if dept not in enrolled_by_branch:
            continue
        seen_by_branch[dept] += 1
        if status == "Late":
            late_by_branch[dept] += 1
            present_by_branch[dept] += 1
        elif status == "Excused":
            excused_by_branch[dept] += 1
        else:
            present_by_branch[dept] += 1

    breakdown = []
    for b in VALID_BRANCHES:
        enrolled = enrolled_by_branch[b]
        breakdown.append(
            {
                "branch": b,
                "enrolled": enrolled,
                "present": present_by_branch[b],
                "late": late_by_branch[b],
                "excused": excused_by_branch[b],
                "absent": max(0, enrolled - seen_by_branch[b]),
            }
        )
    return breakdown


def get_summary_stats(
    date_str: Optional[str] = None,
    branch: Optional[str] = None,
) -> dict:
    """Compute real-time attendance KPI counts for `date_str` (optionally branch-filtered)."""
    target = date_str or datetime.now().date().isoformat()
    bf = _clean_branch_filter(branch)

    conn = get_connection()
    try:
        if bf:
            enrolled = conn.execute(
                "SELECT COUNT(*) FROM people WHERE UPPER(department) = ?", (bf,)
            ).fetchone()[0]
            rows = conn.execute(
                """
                SELECT a.person_id, a.status
                FROM attendance a
                JOIN people p ON a.person_id = p.id
                WHERE a.date = date(?) AND UPPER(p.department) = ?
                """,
                (target, bf),
            ).fetchall()
        else:
            enrolled = conn.execute("SELECT COUNT(*) FROM people").fetchone()[0]
            rows = conn.execute(
                """
                SELECT person_id, status
                FROM attendance
                WHERE date = date(?)
                """,
                (target,),
            ).fetchall()
    finally:
        conn.close()

    by_person: dict[int, str] = {}
    for pid, status in rows:
        by_person[pid] = status or "Present"

    on_time = sum(1 for s in by_person.values() if s == "Present")
    late = sum(1 for s in by_person.values() if s == "Late")
    excused = sum(1 for s in by_person.values() if s == "Excused")
    present_today = on_time + late
    absent_today = max(0, enrolled - len(by_person))
    rate = round((present_today / enrolled) * 100.0, 1) if enrolled > 0 else 0.0

    return {
        "date": target,
        "branch": bf or "ALL",
        "enrolled": enrolled,
        "present_today": present_today,
        "on_time_today": on_time,
        "late_today": late,
        "excused_today": excused,
        "absent_today": absent_today,
        "attendance_rate_pct": rate,
        "last_scan": get_last_scan_timestamp(branch=bf),
        "branch_breakdown": get_branch_breakdown(target),
        "blocked_spoofs_today": count_spoof_logs_for_date(target),
    }


def _row_to_attendance_dict(row) -> dict:
    (
        rec_id,
        person_id,
        name,
        member_code,
        department,
        ts,
        check_out,
        duration_mins,
        status,
        confidence,
        liveness_verified,
        method,
        original_status,
        override_reason,
        updated_at,
    ) = row
    roll_no = member_code or ""
    branch = department or ""
    return {
        "id": rec_id,
        "person_id": person_id,
        "name": name,
        "roll_no": roll_no,
        "branch": branch,
        "member_code": roll_no,
        "department": branch,
        "timestamp": ts,
        "marked_at": ts,
        "marked_time": _format_hhmm(ts),
        "check_in_time": ts,
        "check_out_time": check_out,
        "duration_minutes": duration_mins,
        "status": status or "Present",
        "original_status": original_status or None,
        "override_reason": override_reason or "",
        "updated_at": updated_at,
        "confidence": round(float(confidence), 1) if confidence is not None else None,
        "liveness_verified": bool(liveness_verified),
        "method": method or "face",
    }


def get_attendance_for_date(
    date_str: str,
    branch: Optional[str] = None,
) -> list[dict]:
    """Return attendance entries for `date_str` (optionally filtered by branch)."""
    bf = _clean_branch_filter(branch)
    conn = get_connection()
    try:
        sql = """
            SELECT a.id, a.person_id, p.name, p.member_code, p.department,
                   a.timestamp, a.check_out_time, a.duration_minutes,
                   a.status, a.confidence, a.liveness_verified, a.method,
                   a.original_status, a.override_reason, a.updated_at
            FROM attendance a
            JOIN people p ON a.person_id = p.id
            WHERE (
                a.date = date(?)
                OR (
                    (a.date IS NULL OR a.date = '')
                    AND COALESCE(NULLIF(date(a.timestamp), ''), substr(a.timestamp, 1, 10)) = date(?)
                )
            )
        """
        params: list = [date_str, date_str]
        if bf:
            sql += " AND UPPER(p.department) = ?"
            params.append(bf)
        sql += " ORDER BY COALESCE(a.check_out_time, a.timestamp) DESC, a.id DESC"
        rows = conn.execute(sql, params).fetchall()
        return [_row_to_attendance_dict(r) for r in rows]
    finally:
        conn.close()


def get_attendance_range(
    start_date: str,
    end_date: str,
    branch: Optional[str] = None,
) -> list[dict]:
    """Return attendance entries between `start_date` and `end_date` inclusive."""
    bf = _clean_branch_filter(branch)
    conn = get_connection()
    try:
        sql = """
            SELECT a.id, a.person_id, p.name, p.member_code, p.department,
                   a.timestamp, a.check_out_time, a.duration_minutes,
                   a.status, a.confidence, a.liveness_verified, a.method,
                   a.original_status, a.override_reason, a.updated_at
            FROM attendance a
            JOIN people p ON a.person_id = p.id
            WHERE COALESCE(NULLIF(a.date, ''), NULLIF(date(a.timestamp), ''), substr(a.timestamp, 1, 10)) >= date(?)
              AND COALESCE(NULLIF(a.date, ''), NULLIF(date(a.timestamp), ''), substr(a.timestamp, 1, 10)) <= date(?)
        """
        params: list = [start_date, end_date]
        if bf:
            sql += " AND UPPER(p.department) = ?"
            params.append(bf)
        sql += " ORDER BY a.timestamp ASC, a.id ASC"
        rows = conn.execute(sql, params).fetchall()
        return [_row_to_attendance_dict(r) for r in rows]
    finally:
        conn.close()


def get_absent_for_date(
    date_str: str,
    branch: Optional[str] = None,
) -> list[dict]:
    """Return enrolled members who have no attendance record on `date_str`."""
    bf = _clean_branch_filter(branch)
    conn = get_connection()
    try:
        sql = """
            SELECT p.id, p.name, p.member_code, p.department,
                   (SELECT COUNT(*) FROM embeddings e WHERE e.person_id = p.id) AS emb_count
            FROM people p
            WHERE p.id NOT IN (
                SELECT DISTINCT a.person_id
                FROM attendance a
                WHERE a.date = date(?)
            )
        """
        params: list = [date_str]
        if bf:
            sql += " AND UPPER(p.department) = ?"
            params.append(bf)
        sql += " ORDER BY p.name COLLATE NOCASE"
        rows = conn.execute(sql, params).fetchall()
        return [
            {
                "id": pid,
                "name": name,
                "roll_no": code or "",
                "branch": dept or "",
                "member_code": code or "",
                "department": dept or "",
                "embedding_count": emb_count,
            }
            for pid, name, code, dept, emb_count in rows
        ]
    finally:
        conn.close()


def get_attendance_trends(
    days: int = 7,
    end_date: Optional[str] = None,
    branch: Optional[str] = None,
) -> list[dict]:
    """
    Compute daily attendance breakdown (`present`, `late`, `excused`, `absent`,
    `total_enrolled`) over the trailing `days` window ending on `end_date`.
    """
    end_dt = date.fromisoformat(end_date) if end_date else datetime.now().date()
    start_dt = end_dt - timedelta(days=max(1, days) - 1)
    bf = _clean_branch_filter(branch)

    conn = get_connection()
    try:
        if bf:
            people_rows = conn.execute(
                "SELECT id, created_at FROM people WHERE UPPER(department) = ?", (bf,)
            ).fetchall()
            att_rows = conn.execute(
                """
                SELECT a.date, a.person_id, a.status
                FROM attendance a
                JOIN people p ON a.person_id = p.id
                WHERE a.date >= date(?) AND a.date <= date(?) AND UPPER(p.department) = ?
                """,
                (start_dt.isoformat(), end_dt.isoformat(), bf),
            ).fetchall()
        else:
            people_rows = conn.execute("SELECT id, created_at FROM people").fetchall()
            att_rows = conn.execute(
                """
                SELECT date, person_id, status
                FROM attendance
                WHERE date >= date(?) AND date <= date(?)
                """,
                (start_dt.isoformat(), end_dt.isoformat()),
            ).fetchall()
    finally:
        conn.close()

    enroll_dates = []
    for _pid, created_at in people_rows:
        try:
            enroll_dates.append(datetime.fromisoformat(created_at).date())
        except ValueError:
            enroll_dates.append(end_dt)

    by_day: dict[str, dict[int, str]] = {}
    for day_str, pid, status in att_rows:
        by_day.setdefault(day_str, {})[pid] = status or "Present"

    series = []
    for offset in range(max(1, days)):
        d = start_dt + timedelta(days=offset)
        d_iso = d.isoformat()
        enrolled_on_day = sum(1 for ed in enroll_dates if ed <= d)
        day_map = by_day.get(d_iso, {})
        effective_enrolled = max(enrolled_on_day, len(day_map))
        present = sum(1 for s in day_map.values() if s == "Present")
        late = sum(1 for s in day_map.values() if s == "Late")
        excused = sum(1 for s in day_map.values() if s == "Excused")
        absent = max(0, effective_enrolled - len(day_map))
        series.append(
            {
                "date": d_iso,
                "label": d.strftime("%b %d"),
                "short_day": d.strftime("%a"),
                "present": present,
                "late": late,
                "excused": excused,
                "absent": absent,
                "total_enrolled": effective_enrolled,
            }
        )
    return series


def get_roster_with_stats(
    branch: Optional[str] = None,
    query: Optional[str] = None,
) -> list[dict]:
    """
    Return enrolled members with embedding count, Roll No, Branch, last seen
    timestamp, today's status, and real 30-day attendance rate.
    Supports optional `branch` filter and case-insensitive `query` search across
    name or Roll No.
    """
    today_dt = datetime.now().date()
    today_iso = today_dt.isoformat()
    window_start = (today_dt - timedelta(days=29)).isoformat()
    bf = _clean_branch_filter(branch)
    q_clean = (query or "").strip().lower()

    conn = get_connection()
    try:
        cur = conn.cursor()
        sql_people = """
            SELECT p.id, p.name, p.member_code, p.department, p.created_at,
                   (SELECT COUNT(*) FROM embeddings e WHERE e.person_id = p.id) AS emb_count,
                   (SELECT MAX(COALESCE(a.check_out_time, a.timestamp))
                    FROM attendance a WHERE a.person_id = p.id) AS last_seen
            FROM people p
        """
        clauses: list[str] = []
        params: list = []
        if bf:
            clauses.append("UPPER(p.department) = ?")
            params.append(bf)
        if q_clean:
            like = f"%{q_clean}%"
            clauses.append(
                "(LOWER(p.name) LIKE ? OR LOWER(p.member_code) LIKE ? OR LOWER(p.department) LIKE ?)"
            )
            params.extend([like, like, like])
        if clauses:
            sql_people += " WHERE " + " AND ".join(clauses)
        sql_people += " ORDER BY p.name COLLATE NOCASE"
        people_rows = cur.execute(sql_people, params).fetchall()

        today_rows = cur.execute(
            """
            SELECT person_id, status, check_out_time
            FROM attendance
            WHERE date = date(?)
            """,
            (today_iso,),
        ).fetchall()

        active_dates_rows = cur.execute(
            """
            SELECT DISTINCT date
            FROM attendance
            WHERE date >= date(?) AND date <= date(?)
            """,
            (window_start, today_iso),
        ).fetchall()

        person_att_days = cur.execute(
            """
            SELECT person_id, date, status
            FROM attendance
            WHERE date >= date(?) AND date <= date(?)
            """,
            (window_start, today_iso),
        ).fetchall()
    finally:
        conn.close()

    today_status_map: dict[int, tuple[str, Optional[str]]] = {
        pid: (status or "Present", checkout)
        for pid, status, checkout in today_rows
    }
    active_dates = [r[0] for r in active_dates_rows if r[0]]

    present_dates_by_person: dict[int, set[str]] = {}
    any_dates_by_person: dict[int, set[str]] = {}
    for pid, d_str, status in person_att_days:
        if not d_str:
            continue
        any_dates_by_person.setdefault(pid, set()).add(d_str)
        if status in ("Present", "Late"):
            present_dates_by_person.setdefault(pid, set()).add(d_str)

    result = []
    for pid, name, member_code, department, created_at, emb_count, last_seen in people_rows:
        try:
            enroll_date_str = datetime.fromisoformat(created_at).date().isoformat()
        except ValueError:
            enroll_date_str = today_iso

        tracked_dates = {d for d in active_dates if d >= enroll_date_str}
        tracked_dates.update(any_dates_by_person.get(pid, set()))
        attended_days = len(present_dates_by_person.get(pid, set()))
        tracked_days = len(tracked_dates)
        pct_30d = (
            round(min(100.0, (attended_days / tracked_days) * 100.0), 1)
            if tracked_days > 0
            else 0.0
        )

        t_info = today_status_map.get(pid)
        seen_today = t_info is not None and t_info[0] in ("Present", "Late")
        status_today = t_info[0] if t_info else "Absent"
        roll_no = member_code or ""
        br = department or ""

        result.append(
            {
                "id": pid,
                "name": name,
                "roll_no": roll_no,
                "branch": br,
                "member_code": roll_no,
                "department": br,
                "created_at": created_at,
                "embedding_count": emb_count,
                "last_seen": last_seen,
                "seen_today": seen_today,
                "status_today": status_today,
                "checked_out_today": bool(t_info and t_info[1]),
                "attendance_pct_30d": pct_30d,
                "attended_days_30d": attended_days,
                "tracked_days_30d": tracked_days,
            }
        )
    return result


def get_person_history(person_id: int) -> Optional[dict]:
    """
    Return full attendance history and summary counts for `person_id` using
    real SQLite records, or None if the student does not exist.
    """
    conn = get_connection()
    try:
        cur = conn.cursor()
        person_row = cur.execute(
            """
            SELECT p.id, p.name, p.member_code, p.department, p.created_at,
                   (SELECT COUNT(*) FROM embeddings e WHERE e.person_id = p.id) AS emb_count
            FROM people p
            WHERE p.id = ?
            """,
            (person_id,),
        ).fetchone()
        if not person_row:
            return None

        pid, name, member_code, department, created_at, emb_count = person_row
        att_rows = cur.execute(
            """
            SELECT a.id, a.date, a.timestamp, a.status, a.original_status,
                   a.override_reason, a.updated_at, a.confidence,
                   a.liveness_verified, a.method
            FROM attendance a
            WHERE a.person_id = ?
            ORDER BY a.date DESC, a.timestamp DESC
            """,
            (pid,),
        ).fetchall()

        try:
            enroll_date = datetime.fromisoformat(created_at).date().isoformat()
        except ValueError:
            enroll_date = datetime.now().date().isoformat()

        active_dates = {
            r[0]
            for r in cur.execute(
                "SELECT DISTINCT date FROM attendance WHERE date >= date(?)",
                (enroll_date,),
            ).fetchall()
            if r[0]
        }
    finally:
        conn.close()

    history = []
    present_count = 0
    late_count = 0
    excused_count = 0
    attended_dates: set[str] = set()

    for (
        rec_id,
        d_str,
        ts,
        status,
        orig_status,
        reason,
        updated_at,
        conf,
        liv,
        method,
    ) in att_rows:
        eff_status = status or "Present"
        if eff_status == "Late":
            late_count += 1
        elif eff_status == "Excused":
            excused_count += 1
        else:
            present_count += 1
        if d_str:
            attended_dates.add(d_str)
            active_dates.add(d_str)

        history.append(
            {
                "id": rec_id,
                "date": d_str,
                "timestamp": ts,
                "marked_time": _format_hhmm(ts),
                "status": eff_status,
                "original_status": orig_status or None,
                "override_reason": reason or "",
                "updated_at": updated_at,
                "confidence": round(float(conf), 1) if conf is not None else None,
                "liveness_verified": bool(liv),
                "method": method or "face",
            }
        )

    tracked_days = len(active_dates)
    total_marked = present_count + late_count + excused_count
    pct = (
        round(min(100.0, ((present_count + late_count) / tracked_days) * 100.0), 1)
        if tracked_days > 0
        else 0.0
    )

    return {
        "person": {
            "id": pid,
            "name": name,
            "roll_no": member_code or "",
            "branch": department or "",
            "embedding_count": emb_count,
            "created_at": created_at,
        },
        "stats": {
            "total_days_marked": total_marked,
            "present_count": present_count,
            "late_count": late_count,
            "excused_count": excused_count,
            "tracked_days": tracked_days,
            "attendance_pct": pct,
        },
        "history": history,
    }


def wipe_all() -> None:
    """Clear all enrolled people, embeddings, and attendance logs (settings preserved)."""
    conn = get_connection()
    try:
        conn.executescript(
            "DELETE FROM attendance; DELETE FROM embeddings; DELETE FROM people;"
        )
        conn.commit()
        _bump_cache_epoch()
    finally:
        conn.close()

    ensure_directories()
    with DEFAULT_EXPORT_CSV.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADERS)


def _safe_export_date_time(timestamp: str, fallback_date: Optional[str] = None) -> tuple[str, str]:
    """Extract normalized `(YYYY-MM-DD, HH:MM:SS)` even for legacy/space-separated timestamps."""
    raw_ts = (timestamp or "").strip()
    try:
        dt_in = datetime.fromisoformat(raw_ts.replace(" ", "T"))
        return dt_in.date().isoformat(), dt_in.strftime("%H:%M:%S")
    except ValueError:
        d_part = raw_ts[:10] if len(raw_ts) >= 10 else (fallback_date or "")
        t_part = raw_ts[11:19] if len(raw_ts) >= 19 else "00:00:00"
        return d_part, t_part


def _prepare_attendance_export(
    date_str: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    branch: Optional[str] = None,
) -> tuple[list[list], str, str]:
    """Backfill any missing attendance `date` cells and return aligned export rows."""
    ensure_directories()
    conn = get_connection()
    try:
        cur = conn.execute(
            """
            UPDATE attendance
            SET date = COALESCE(NULLIF(date(timestamp), ''), substr(timestamp, 1, 10))
            WHERE date IS NULL OR date = ''
            """
        )
        if cur.rowcount:
            conn.commit()
    finally:
        conn.close()

    bf = _clean_branch_filter(branch)
    if start_date and end_date:
        if start_date > end_date:
            start_date, end_date = end_date, start_date
        records = get_attendance_range(start_date, end_date, branch=bf)
        suffix = f"{start_date}_to_{end_date}"
        fallback = start_date
    else:
        target_date = date_str or datetime.now().date().isoformat()
        records = get_attendance_for_date(target_date, branch=bf)
        suffix = target_date
        fallback = target_date

    prefix = f"truemark_{bf}" if bf else "truemark_attendance"
    stem = f"{prefix}_{suffix}"

    export_rows = []
    for row in records:
        d_str, t_str = _safe_export_date_time(row.get("timestamp", ""), fallback_date=fallback)
        export_rows.append(
            [
                row.get("roll_no", ""),
                row.get("name", ""),
                row.get("branch", ""),
                d_str,
                t_str,
                row.get("status", "Present"),
                row.get("original_status") or "",
                row.get("override_reason") or "",
                row.get("method", "face"),
            ]
        )
    return export_rows, stem, suffix


def export_attendance_csv(
    date_str: Optional[str] = None,
    output_path: Optional[Path] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    branch: Optional[str] = None,
) -> tuple[Path, int]:
    """
    Export attendance records for a single `date_str` or `[start_date, end_date]`
    range (optionally filtered by `branch`) to a UTF-8 BOM CSV file.
    """
    rows, stem, _suffix = _prepare_attendance_export(
        date_str=date_str, start_date=start_date, end_date=end_date, branch=branch
    )
    if output_path is None:
        output_path = ATTENDANCE_DIR / f"{stem}.csv"

    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADERS)
        writer.writerows(rows)

    return output_path, len(rows)


def export_attendance_xlsx(
    date_str: Optional[str] = None,
    output_path: Optional[Path] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    branch: Optional[str] = None,
) -> tuple[Path, int]:
    """
    Export attendance records for a single `date_str` or `[start_date, end_date]`
    range (optionally filtered by `branch`) to a native `.xlsx` workbook with
    explicit column widths preventing Excel `######` date truncation.
    """
    rows, stem, suffix = _prepare_attendance_export(
        date_str=date_str, start_date=start_date, end_date=end_date, branch=branch
    )
    if output_path is None:
        output_path = ATTENDANCE_DIR / f"{stem}.xlsx"

    write_attendance_xlsx(
        output_path=output_path,
        headers=CSV_HEADERS,
        rows=rows,
        sheet_name=f"TrueMark {suffix}",
    )
    return output_path, len(rows)


# ---------------------------------------------------------------------------
# Spoof Attempt Audit Logs
# ---------------------------------------------------------------------------


def _parse_triggers(raw_triggers: str) -> list[str]:
    if not raw_triggers:
        return []
    try:
        parsed = json.loads(raw_triggers)
        if isinstance(parsed, list):
            return [str(t) for t in parsed if str(t).strip()]
    except (ValueError, TypeError):
        pass
    return [p.strip() for p in str(raw_triggers).split(",") if p.strip()]


def log_spoof_attempt(
    spoof_score: float,
    triggers: Sequence[str],
    sensitivity: str = "balanced",
    mode: str = "strict",
    now: Optional[datetime] = None,
) -> dict:
    """Persist a blocked presentation attack attempt in SQLite `spoof_logs`."""
    dt = datetime.now() if now is None else now
    date_str = dt.date().isoformat()
    ts_str = dt.isoformat()
    score_val = round(float(spoof_score), 3)
    trig_list = [str(t) for t in triggers if str(t).strip()]
    trig_json = json.dumps(trig_list)

    conn = get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO spoof_logs (date, timestamp, spoof_score, triggers, sensitivity, mode)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (date_str, ts_str, score_val, trig_json, str(sensitivity), str(mode)),
        )
        conn.commit()
        rec_id = cur.lastrowid
    finally:
        conn.close()

    return {
        "id": rec_id,
        "date": date_str,
        "timestamp": ts_str,
        "time": _format_hhmm(ts_str),
        "spoof_score": score_val,
        "spoof_pct": int(round(score_val * 100.0)),
        "triggers": trig_list,
        "sensitivity": str(sensitivity),
        "mode": str(mode),
    }


def count_spoof_logs_for_date(date_str: Optional[str] = None) -> int:
    """Return total blocked spoof attempts logged on `date_str`."""
    target = date_str or datetime.now().date().isoformat()
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM spoof_logs WHERE date = date(?)",
            (target,),
        ).fetchone()
        return int(row[0]) if row else 0
    except sqlite3.OperationalError:
        return 0
    finally:
        conn.close()


def get_spoof_logs(date_str: Optional[str] = None) -> dict:
    """Return blocked spoof attempts for `date_str` ordered newest first, plus total."""
    target = date_str or datetime.now().date().isoformat()
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT id, date, timestamp, spoof_score, triggers, sensitivity, mode
            FROM spoof_logs
            WHERE date = date(?)
            ORDER BY timestamp DESC, id DESC
            """,
            (target,),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    finally:
        conn.close()

    logs = []
    for rec_id, d_val, ts_val, score_val, trig_raw, sens_val, mode_val in rows:
        score_f = round(float(score_val), 3)
        logs.append(
            {
                "id": rec_id,
                "date": d_val,
                "timestamp": ts_val,
                "time": _format_hhmm(ts_val),
                "spoof_score": score_f,
                "spoof_pct": int(round(score_f * 100.0)),
                "triggers": _parse_triggers(trig_raw),
                "sensitivity": sens_val,
                "mode": mode_val,
            }
        )
    return {
        "date": target,
        "total": len(logs),
        "logs": logs,
    }


def clear_spoof_logs(date_str: Optional[str] = None) -> int:
    """Delete blocked spoof audit entries for `date_str`, returning deleted count."""
    target = date_str or datetime.now().date().isoformat()
    conn = get_connection()
    try:
        cur = conn.execute("DELETE FROM spoof_logs WHERE date = date(?)", (target,))
        conn.commit()
        return int(cur.rowcount)
    finally:
        conn.close()
