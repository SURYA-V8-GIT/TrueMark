"""
SQLite storage, safe additive migrations, settings persistence, attendance state
machine, and CSV export helpers for VisionAttend.

Schema:
    people(id, name, created_at, member_code, department)
    embeddings(id, person_id, vector BLOB, dim INT, pose_label TEXT)
    attendance(id, person_id, timestamp, check_out_time, duration_minutes,
               status, confidence, liveness_verified, method)
    settings(key, value)
"""

import csv
from datetime import date, datetime, timedelta
import math
from pathlib import Path
import sqlite3
import threading
from typing import Optional

import numpy as np

from .config import (
    ATTENDANCE_DIR,
    CSV_HEADERS,
    DB_PATH as CONFIG_DB_PATH,
    DEFAULT_EXPORT_CSV,
    DEFAULT_SETTINGS,
    ensure_directories,
)

# Module-level path reference so tests can safely point `db.DB_PATH` at a temp file.
DB_PATH = CONFIG_DB_PATH

_epoch_lock = threading.Lock()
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


def get_connection() -> sqlite3.Connection:
    """Open a SQLite connection to the VisionAttend database with foreign keys enabled."""
    if DB_PATH == CONFIG_DB_PATH:
        ensure_directories()
    else:
        Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def ensure_empty_export_header() -> None:
    """Ensure the default attendance export CSV exists with clean headers when empty."""
    ensure_directories()
    if not DEFAULT_EXPORT_CSV.exists():
        with DEFAULT_EXPORT_CSV.open("w", newline="", encoding="utf-8") as handle:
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
    Initialize database tables, apply safe additive migrations, and seed default
    settings without dropping or mutating existing user records.
    """
    if DB_PATH == CONFIG_DB_PATH:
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
            """
        )

        # Additive migrations guarded by PRAGMA table_info
        _add_column_if_missing(conn, "people", "member_code", "TEXT NOT NULL DEFAULT ''")
        _add_column_if_missing(conn, "people", "department", "TEXT NOT NULL DEFAULT ''")

        _add_column_if_missing(conn, "attendance", "check_out_time", "TEXT")
        _add_column_if_missing(conn, "attendance", "duration_minutes", "REAL")
        _add_column_if_missing(conn, "attendance", "status", "TEXT NOT NULL DEFAULT 'Present'")
        _add_column_if_missing(conn, "attendance", "confidence", "REAL")
        _add_column_if_missing(
            conn, "attendance", "liveness_verified", "INTEGER NOT NULL DEFAULT 0"
        )
        _add_column_if_missing(conn, "attendance", "method", "TEXT NOT NULL DEFAULT 'face'")

        _seed_default_settings(conn)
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
        "recognition_threshold": round(
            float(
                raw.get("recognition_threshold", DEFAULT_SETTINGS["recognition_threshold"])
            ),
            3,
        ),
        "liveness_required": _parse_bool(
            raw.get("liveness_required", DEFAULT_SETTINGS["liveness_required"])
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


def add_person(
    name: str,
    member_code: str = "",
    department: str = "",
) -> int:
    """
    Insert a person by name if missing and return their numeric id.
    If the person already exists and optional metadata is supplied, fill missing
    member_code/department fields.
    """
    clean_name = name.strip()
    clean_code = (member_code or "").strip()
    clean_dept = (department or "").strip()

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT OR IGNORE INTO people (name, created_at, member_code, department) "
            "VALUES (?, ?, ?, ?)",
            (clean_name, datetime.now().isoformat(), clean_code, clean_dept),
        )
        cur.execute(
            "SELECT id, member_code, department FROM people WHERE name = ?",
            (clean_name,),
        )
        person_id, existing_code, existing_dept = cur.fetchone()

        if (clean_code and not existing_code) or (clean_dept and not existing_dept):
            cur.execute(
                "UPDATE people SET member_code = ?, department = ? WHERE id = ?",
                (
                    clean_code or existing_code,
                    clean_dept or existing_dept,
                    person_id,
                ),
            )
        conn.commit()
        _bump_cache_epoch()
        return person_id
    finally:
        conn.close()


def add_embedding(person_id: int, vector: np.ndarray, pose_label: str = "") -> None:
    """Store a float32 face embedding vector for an enrolled person."""
    vec = vector.astype(np.float32)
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
    """Return [(person_id, name, member_code, department, np.ndarray), ...] for cache."""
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


def rename_person(old_name: str, new_name: str) -> bool:
    """Rename an enrolled person while preserving embeddings and attendance history."""
    ok, _ = update_person(old_name, new_name=new_name)
    return ok


def update_person(
    old_name: str,
    new_name: Optional[str] = None,
    member_code: Optional[str] = None,
    department: Optional[str] = None,
) -> tuple[bool, str]:
    """Update an enrolled member's name, member_code, and/or department."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT id, name, member_code, department FROM people WHERE name = ?",
            (old_name,),
        )
        row = cur.fetchone()
        if not row:
            return False, "Member not found."

        person_id, cur_name, cur_code, cur_dept = row
        target_name = cur_name if new_name is None else new_name.strip()
        if not target_name:
            return False, "Name cannot be empty."

        if target_name != cur_name:
            cur.execute("SELECT id FROM people WHERE name = ?", (target_name,))
            clash = cur.fetchone()
            if clash and clash[0] != person_id:
                return False, "That name is already taken."

        target_code = cur_code if member_code is None else member_code.strip()
        target_dept = cur_dept if department is None else department.strip()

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
# Attendance State Machine & Manual Overrides
# ---------------------------------------------------------------------------


def _compute_arrival_status(now: datetime, work_start_time: str, grace_minutes: int) -> str:
    try:
        t = datetime.strptime(work_start_time, "%H:%M").time()
    except ValueError:
        t = datetime.strptime("09:30", "%H:%M").time()
    cutoff = datetime.combine(now.date(), t) + timedelta(minutes=int(grace_minutes))
    return "Late" if now > cutoff else "Present"


def process_attendance_scan(
    person_id: int,
    confidence: Optional[float] = None,
    liveness_verified: bool = False,
    method: str = "face",
    now: Optional[datetime] = None,
) -> dict:
    """
    Execute the Check-In -> Cooldown -> Check-Out state machine for `person_id`.

    Returns a dictionary containing `action` (`checked_in` | `already_checked_in`
    | `checked_out` | `already_checked_out`), `logged`, `status`, `check_in_time`,
    `check_out_time`, `duration_minutes`, and `cooldown_remaining`.
    """
    current_dt = now or datetime.now()
    today_iso = current_dt.date().isoformat()
    settings = get_settings()

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, timestamp, check_out_time, duration_minutes, status, method
            FROM attendance
            WHERE person_id = ? AND date(timestamp) = date(?)
            ORDER BY timestamp DESC LIMIT 1
            """,
            (person_id, today_iso),
        )
        row = cur.fetchone()

        if row is None:
            status = _compute_arrival_status(
                current_dt,
                settings["work_start_time"],
                settings["late_grace_minutes"],
            )
            cur.execute(
                """
                INSERT INTO attendance
                    (person_id, timestamp, check_out_time, duration_minutes, status,
                     confidence, liveness_verified, method)
                VALUES (?, ?, NULL, NULL, ?, ?, ?, ?)
                """,
                (
                    person_id,
                    current_dt.isoformat(),
                    status,
                    confidence,
                    1 if liveness_verified else 0,
                    method,
                ),
            )
            conn.commit()
            return {
                "record_id": cur.lastrowid,
                "action": "checked_in",
                "logged": True,
                "status": status,
                "check_in_time": current_dt.isoformat(),
                "check_out_time": None,
                "duration_minutes": None,
                "cooldown_remaining": settings["checkout_cooldown_seconds"],
            }

        rec_id, ts_str, check_out_str, duration_mins, existing_status, existing_method = row

        # If a member was previously marked Excused manually and then arrives via camera
        if existing_status == "Excused" and existing_method == "manual" and method == "face":
            new_status = _compute_arrival_status(
                current_dt,
                settings["work_start_time"],
                settings["late_grace_minutes"],
            )
            cur.execute(
                """
                UPDATE attendance
                SET timestamp = ?, check_out_time = NULL, duration_minutes = NULL,
                    status = ?, confidence = ?, liveness_verified = ?, method = 'face'
                WHERE id = ?
                """,
                (
                    current_dt.isoformat(),
                    new_status,
                    confidence,
                    1 if liveness_verified else 0,
                    rec_id,
                ),
            )
            conn.commit()
            return {
                "record_id": rec_id,
                "action": "checked_in",
                "logged": True,
                "status": new_status,
                "check_in_time": current_dt.isoformat(),
                "check_out_time": None,
                "duration_minutes": None,
                "cooldown_remaining": settings["checkout_cooldown_seconds"],
            }

        if check_out_str is not None:
            return {
                "record_id": rec_id,
                "action": "already_checked_out",
                "logged": False,
                "status": existing_status,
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
                "action": "already_checked_in",
                "logged": False,
                "status": existing_status,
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
            "action": "checked_out",
            "logged": True,
            "status": existing_status,
            "check_in_time": ts_str,
            "check_out_time": current_dt.isoformat(),
            "duration_minutes": duration,
            "cooldown_remaining": 0,
        }
    finally:
        conn.close()


def log_attendance(person_id: int, dedupe_minutes: int = 5) -> bool:
    """
    Backwards-compatible helper used by legacy callers/CLI: records check-in/out
    unless already logged within `dedupe_minutes`.
    """
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT timestamp, check_out_time FROM attendance
            WHERE person_id = ?
            ORDER BY timestamp DESC LIMIT 1
            """,
            (person_id,),
        )
        row = cur.fetchone()
    finally:
        conn.close()

    now = datetime.now()
    if row:
        last_ts = row[1] or row[0]
        last_seen = datetime.fromisoformat(last_ts)
        if (now - last_seen).total_seconds() < dedupe_minutes * 60:
            return False

    result = process_attendance_scan(person_id, now=now)
    return bool(result.get("logged"))


def record_manual_attendance(
    person_id: Optional[int] = None,
    name: Optional[str] = None,
    date_str: Optional[str] = None,
    status: str = "Present",
) -> Optional[dict]:
    """
    Manually mark an enrolled member Present, Late, or Excused for `date_str`
    with `method='manual'`.
    """
    if status not in VALID_ATTENDANCE_STATUSES:
        raise ValueError(f"status must be one of {VALID_ATTENDANCE_STATUSES}")

    target_date = date_str or datetime.now().date().isoformat()
    today_iso = datetime.now().date().isoformat()
    if target_date == today_iso:
        ts_dt = datetime.now()
    else:
        ts_dt = datetime.fromisoformat(f"{target_date}T09:30:00")

    conn = get_connection()
    try:
        cur = conn.cursor()
        if person_id is None and name is not None:
            cur.execute("SELECT id, name FROM people WHERE name = ?", (name.strip(),))
            person_row = cur.fetchone()
        elif person_id is not None:
            cur.execute("SELECT id, name FROM people WHERE id = ?", (person_id,))
            person_row = cur.fetchone()
        else:
            return None

        if not person_row:
            return None

        pid, pname = person_row
        cur.execute(
            """
            SELECT id, timestamp FROM attendance
            WHERE person_id = ? AND date(timestamp) = date(?)
            ORDER BY timestamp DESC LIMIT 1
            """,
            (pid, target_date),
        )
        existing = cur.fetchone()
        if existing:
            rec_id, existing_ts = existing
            cur.execute(
                """
                UPDATE attendance
                SET status = ?, method = 'manual', liveness_verified = 0
                WHERE id = ?
                """,
                (status, rec_id),
            )
            conn.commit()
            return {
                "id": rec_id,
                "person_id": pid,
                "name": pname,
                "timestamp": existing_ts,
                "status": status,
                "method": "manual",
            }

        cur.execute(
            """
            INSERT INTO attendance
                (person_id, timestamp, check_out_time, duration_minutes, status,
                 confidence, liveness_verified, method)
            VALUES (?, ?, NULL, NULL, ?, NULL, 0, 'manual')
            """,
            (pid, ts_dt.isoformat(), status),
        )
        conn.commit()
        return {
            "id": cur.lastrowid,
            "person_id": pid,
            "name": pname,
            "timestamp": ts_dt.isoformat(),
            "status": status,
            "method": "manual",
        }
    finally:
        conn.close()


def update_attendance_record(record_id: int, status: str) -> bool:
    """Update the attendance status (`Present` | `Late` | `Excused`) of a record."""
    if status not in VALID_ATTENDANCE_STATUSES:
        raise ValueError(f"status must be one of {VALID_ATTENDANCE_STATUSES}")
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "UPDATE attendance SET status = ? WHERE id = ?",
            (status, record_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def delete_attendance_record(record_id: int) -> bool:
    """Delete a single attendance entry by primary key id."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM attendance WHERE id = ?", (record_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Queries & Analytics (100% real SQLite data)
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
            WHERE date(a.timestamp) = date('now', 'localtime')
            ORDER BY a.timestamp
            """
        )
        return cur.fetchall()
    finally:
        conn.close()


def count_people() -> int:
    """Return the total number of enrolled people."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM people")
        return cur.fetchone()[0]
    finally:
        conn.close()


def count_attendance_on(date_str: str) -> int:
    """Count distinct people logged as Present or Late on `date_str` (YYYY-MM-DD)."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT COUNT(DISTINCT person_id)
            FROM attendance
            WHERE date(timestamp) = date(?)
              AND status IN ('Present', 'Late')
            """,
            (date_str,),
        )
        return cur.fetchone()[0]
    finally:
        conn.close()


def get_last_scan_timestamp() -> Optional[str]:
    """Return the ISO timestamp of the most recent check-in or check-out event."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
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
        )
        row = cur.fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def get_summary_stats(date_str: Optional[str] = None) -> dict:
    """Compute real-time attendance KPI counts for `date_str` (default today)."""
    target = date_str or datetime.now().date().isoformat()
    conn = get_connection()
    try:
        cur = conn.cursor()
        enrolled = cur.execute("SELECT COUNT(*) FROM people").fetchone()[0]
        rows = cur.execute(
            """
            SELECT person_id, status
            FROM attendance
            WHERE date(timestamp) = date(?)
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
        "enrolled": enrolled,
        "present_today": present_today,
        "on_time_today": on_time,
        "late_today": late,
        "excused_today": excused,
        "absent_today": absent_today,
        "attendance_rate_pct": rate,
        "last_scan": get_last_scan_timestamp(),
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
    ) = row
    return {
        "id": rec_id,
        "person_id": person_id,
        "name": name,
        "member_code": member_code or "",
        "department": department or "",
        "timestamp": ts,
        "check_in_time": ts,
        "check_out_time": check_out,
        "duration_minutes": duration_mins,
        "status": status or "Present",
        "confidence": round(float(confidence), 1) if confidence is not None else None,
        "liveness_verified": bool(liveness_verified),
        "method": method or "face",
    }


def get_attendance_for_date(date_str: str) -> list[dict]:
    """Return full attendance entries for `date_str` (YYYY-MM-DD), newest first."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT a.id, a.person_id, p.name, p.member_code, p.department,
                   a.timestamp, a.check_out_time, a.duration_minutes,
                   a.status, a.confidence, a.liveness_verified, a.method
            FROM attendance a
            JOIN people p ON a.person_id = p.id
            WHERE date(a.timestamp) = date(?)
            ORDER BY COALESCE(a.check_out_time, a.timestamp) DESC, a.id DESC
            """,
            (date_str,),
        )
        rows = cur.fetchall()
        return [_row_to_attendance_dict(r) for r in rows]
    finally:
        conn.close()


def get_attendance_range(start_date: str, end_date: str) -> list[dict]:
    """Return attendance entries between `start_date` and `end_date` inclusive."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT a.id, a.person_id, p.name, p.member_code, p.department,
                   a.timestamp, a.check_out_time, a.duration_minutes,
                   a.status, a.confidence, a.liveness_verified, a.method
            FROM attendance a
            JOIN people p ON a.person_id = p.id
            WHERE date(a.timestamp) >= date(?) AND date(a.timestamp) <= date(?)
            ORDER BY a.timestamp ASC, a.id ASC
            """,
            (start_date, end_date),
        )
        rows = cur.fetchall()
        return [_row_to_attendance_dict(r) for r in rows]
    finally:
        conn.close()


def get_absent_for_date(date_str: str) -> list[dict]:
    """Return all enrolled members who have no attendance record on `date_str`."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT p.id, p.name, p.member_code, p.department,
                   (SELECT COUNT(*) FROM embeddings e WHERE e.person_id = p.id) AS emb_count
            FROM people p
            WHERE p.id NOT IN (
                SELECT DISTINCT a.person_id
                FROM attendance a
                WHERE date(a.timestamp) = date(?)
            )
            ORDER BY p.name COLLATE NOCASE
            """,
            (date_str,),
        )
        rows = cur.fetchall()
        return [
            {
                "id": pid,
                "name": name,
                "member_code": code or "",
                "department": dept or "",
                "embedding_count": emb_count,
            }
            for pid, name, code, dept, emb_count in rows
        ]
    finally:
        conn.close()


def get_attendance_trends(days: int = 7, end_date: Optional[str] = None) -> list[dict]:
    """
    Compute daily attendance breakdown (`present`, `late`, `excused`, `absent`,
    `total_enrolled`) over the trailing `days` window ending on `end_date`.
    All counts derive strictly from persisted SQLite rows.
    """
    end_dt = date.fromisoformat(end_date) if end_date else datetime.now().date()
    start_dt = end_dt - timedelta(days=max(1, days) - 1)

    conn = get_connection()
    try:
        people_rows = conn.execute("SELECT id, created_at FROM people").fetchall()
        att_rows = conn.execute(
            """
            SELECT date(timestamp) AS day_str, person_id, status
            FROM attendance
            WHERE date(timestamp) >= date(?) AND date(timestamp) <= date(?)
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
        # If attendance was recorded earlier than created_at (e.g. imported/manual),
        # ensure total_enrolled is never less than distinct recorded members.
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


def get_roster_with_stats() -> list[dict]:
    """
    Return enrolled members with embedding count, last seen timestamp, today's
    status, and real 30-day attendance rate computed from SQLite history.
    """
    today_dt = datetime.now().date()
    today_iso = today_dt.isoformat()
    window_start = (today_dt - timedelta(days=29)).isoformat()

    conn = get_connection()
    try:
        cur = conn.cursor()
        people_rows = cur.execute(
            """
            SELECT p.id, p.name, p.member_code, p.department, p.created_at,
                   (SELECT COUNT(*) FROM embeddings e WHERE e.person_id = p.id) AS emb_count,
                   (SELECT MAX(COALESCE(a.check_out_time, a.timestamp))
                    FROM attendance a WHERE a.person_id = p.id) AS last_seen
            FROM people p
            ORDER BY p.name COLLATE NOCASE
            """
        ).fetchall()

        today_rows = cur.execute(
            """
            SELECT person_id, status, check_out_time
            FROM attendance
            WHERE date(timestamp) = date(?)
            """,
            (today_iso,),
        ).fetchall()

        active_dates_rows = cur.execute(
            """
            SELECT DISTINCT date(timestamp)
            FROM attendance
            WHERE date(timestamp) >= date(?) AND date(timestamp) <= date(?)
            """,
            (window_start, today_iso),
        ).fetchall()

        person_att_days = cur.execute(
            """
            SELECT person_id, date(timestamp), status
            FROM attendance
            WHERE date(timestamp) >= date(?) AND date(timestamp) <= date(?)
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

        result.append(
            {
                "id": pid,
                "name": name,
                "member_code": member_code or "",
                "department": department or "",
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
    with DEFAULT_EXPORT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADERS)


def export_attendance_csv(
    date_str: Optional[str] = None,
    output_path: Optional[Path] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> tuple[Path, int]:
    """
    Export attendance records for a single `date_str` or `[start_date, end_date]`
    range to a CSV file in `data/attendance/` and return `(file_path, row_count)`.
    """
    ensure_directories()
    if start_date and end_date:
        if start_date > end_date:
            start_date, end_date = end_date, start_date
        records = get_attendance_range(start_date, end_date)
        suffix = f"{start_date}_to_{end_date}"
    else:
        target_date = date_str or datetime.now().date().isoformat()
        records = get_attendance_for_date(target_date)
        suffix = target_date

    if output_path is None:
        output_path = ATTENDANCE_DIR / f"visionattend_attendance_{suffix}.csv"

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADERS)
        for row in records:
            dt_in = datetime.fromisoformat(row["timestamp"])
            out_str = ""
            if row.get("check_out_time"):
                out_str = datetime.fromisoformat(row["check_out_time"]).strftime("%H:%M:%S")
            dur_str = (
                f"{row['duration_minutes']}"
                if row.get("duration_minutes") is not None
                else ""
            )
            conf_str = (
                f"{row['confidence']}"
                if row.get("confidence") is not None
                else ""
            )
            writer.writerow(
                [
                    row["name"],
                    row.get("member_code", ""),
                    row.get("department", ""),
                    dt_in.date().isoformat(),
                    dt_in.strftime("%H:%M:%S"),
                    out_str,
                    dur_str,
                    row.get("status", "Present"),
                    conf_str,
                    row.get("method", "face"),
                    "Yes" if row.get("liveness_verified") else "No",
                    row["timestamp"],
                ]
            )

    return output_path, len(records)
