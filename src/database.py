"""
SQLite storage and CSV export helpers for VisionAttend.

Schema:
    people(id, name, created_at)
    embeddings(id, person_id, vector BLOB, dim INT, pose_label TEXT)
    attendance(id, person_id, timestamp)

Embeddings are stored as float32 byte blobs (one row per captured pose).
Storing multiple pose embeddings per person and evaluating against all of them
yields stronger recognition across varied head angles than collapsing to a
single averaged vector.
"""

import csv
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from .config import (
    ATTENDANCE_DIR,
    CSV_HEADERS,
    DB_PATH,
    DEFAULT_EXPORT_CSV,
    ensure_directories,
)


def get_connection() -> sqlite3.Connection:
    """Open a SQLite connection to the VisionAttend database with foreign keys enabled."""
    ensure_directories()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def ensure_empty_export_header() -> None:
    """Ensure the default attendance export CSV exists with clean headers when empty."""
    ensure_directories()
    if not DEFAULT_EXPORT_CSV.exists():
        with DEFAULT_EXPORT_CSV.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_HEADERS)


def init_db() -> None:
    """Initialize database tables and required data directories."""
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
            """
        )
        conn.commit()
    finally:
        conn.close()


def add_person(name: str) -> int:
    """Insert a person by name if missing and return their numeric id."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT OR IGNORE INTO people (name, created_at) VALUES (?, ?)",
            (name, datetime.now().isoformat()),
        )
        conn.commit()
        cur.execute("SELECT id FROM people WHERE name = ?", (name,))
        return cur.fetchone()[0]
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


def log_attendance(person_id: int, dedupe_minutes: int = 5) -> bool:
    """
    Record an attendance entry for person_id unless already logged within
    `dedupe_minutes`. Returns True if a new record was written.
    """
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT timestamp FROM attendance
            WHERE person_id = ?
            ORDER BY timestamp DESC LIMIT 1
            """,
            (person_id,),
        )
        row = cur.fetchone()
        now = datetime.now()

        if row:
            last_seen = datetime.fromisoformat(row[0])
            if (now - last_seen).total_seconds() < dedupe_minutes * 60:
                return False

        cur.execute(
            "INSERT INTO attendance (person_id, timestamp) VALUES (?, ?)",
            (person_id, now.isoformat()),
        )
        conn.commit()
        return True
    finally:
        conn.close()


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
    """Count distinct people logged on `date_str` (YYYY-MM-DD)."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT COUNT(DISTINCT person_id) FROM attendance WHERE date(timestamp) = date(?)",
            (date_str,),
        )
        return cur.fetchone()[0]
    finally:
        conn.close()


def get_last_scan_timestamp() -> Optional[str]:
    """Return the ISO timestamp of the most recent attendance event, or None."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT timestamp FROM attendance ORDER BY timestamp DESC LIMIT 1")
        row = cur.fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def get_attendance_for_date(date_str: str):
    """Return [{name, timestamp}, ...] for `date_str` (YYYY-MM-DD), newest first."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT p.name, a.timestamp
            FROM attendance a
            JOIN people p ON a.person_id = p.id
            WHERE date(a.timestamp) = date(?)
            ORDER BY a.timestamp DESC
            """,
            (date_str,),
        )
        rows = cur.fetchall()
        return [{"name": name, "timestamp": ts} for name, ts in rows]
    finally:
        conn.close()


def get_roster_with_stats():
    """
    Return [{name, embedding_count, last_seen, seen_today}, ...] sorted
    alphabetically (case-insensitive).
    """
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT p.id, p.name,
                   (SELECT COUNT(*) FROM embeddings e WHERE e.person_id = p.id) AS emb_count,
                   (SELECT MAX(a.timestamp) FROM attendance a WHERE a.person_id = p.id) AS last_seen
            FROM people p
            ORDER BY p.name COLLATE NOCASE
            """
        )
        rows = cur.fetchall()
    finally:
        conn.close()

    today = datetime.now().date().isoformat()
    result = []
    for _id, name, emb_count, last_seen in rows:
        seen_today = bool(last_seen and last_seen.startswith(today))
        result.append(
            {
                "name": name,
                "embedding_count": emb_count,
                "last_seen": last_seen,
                "seen_today": seen_today,
            }
        )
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
    new_name = new_name.strip()
    if not new_name:
        return False

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT id FROM people WHERE name = ?", (old_name,))
        row = cur.fetchone()
        if not row:
            return False

        cur.execute("SELECT id FROM people WHERE name = ?", (new_name,))
        clash = cur.fetchone()
        if clash and clash[0] != row[0]:
            return False

        cur.execute("UPDATE people SET name = ? WHERE id = ?", (new_name, row[0]))
        conn.commit()
        return True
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
        return deleted
    finally:
        conn.close()


def wipe_all() -> None:
    """Clear all enrolled people, embeddings, and attendance logs."""
    conn = get_connection()
    try:
        conn.executescript("DELETE FROM attendance; DELETE FROM embeddings; DELETE FROM people;")
        conn.commit()
    finally:
        conn.close()

    # Reset default CSV header file cleanly as well.
    with DEFAULT_EXPORT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADERS)


def export_attendance_csv(
    date_str: Optional[str] = None, output_path: Optional[Path] = None
) -> tuple[Path, int]:
    """
    Export attendance records for `date_str` (defaults to today) to a CSV file
    in `data/attendance/` and return (file_path, row_count).
    """
    ensure_directories()
    target_date = date_str or datetime.now().date().isoformat()
    records = get_attendance_for_date(target_date)

    if output_path is None:
        output_path = ATTENDANCE_DIR / f"visionattend_attendance_{target_date}.csv"

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADERS)
        for row in records:
            dt = datetime.fromisoformat(row["timestamp"])
            writer.writerow(
                [
                    row["name"],
                    dt.date().isoformat(),
                    dt.strftime("%H:%M:%S"),
                    row["timestamp"],
                ]
            )

    return output_path, len(records)
