"""
CLI utility to print VisionAttend attendance logs for today or a specified date.
"""

from datetime import datetime
from typing import Optional

from . import database as db
from .config import APP_NAME


def print_attendance(date_str: Optional[str] = None) -> None:
    """Print attendance records for `date_str` (YYYY-MM-DD), defaulting to today."""
    db.init_db()
    target_date = date_str or datetime.now().date().isoformat()
    rows = db.get_attendance_for_date(target_date)

    print(f"\n{APP_NAME} - Attendance Log ({target_date})")
    print("=" * 52)
    if not rows:
        print("No attendance records logged for this date.")
        return

    print(f"{'Name':<24} Timestamp")
    print("-" * 52)
    for row in rows:
        print(f"{row['name']:<24} {row['timestamp']}")


if __name__ == "__main__":
    print_attendance()
