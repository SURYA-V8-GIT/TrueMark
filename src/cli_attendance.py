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
    print("=" * 84)
    if not rows:
        print("No attendance records logged for this date.")
        return

    print(f"{'Roll No':<12} {'Name':<22} {'Branch':<8} {'Status':<10} {'Time':<10} {'Method'}")
    print("-" * 84)
    for row in rows:
        t_in = datetime.fromisoformat(row["timestamp"]).strftime("%H:%M:%S")
        print(
            f"{(row.get('roll_no') or '-'):<12} {row['name']:<22} "
            f"{(row.get('branch') or '-'):<8} {row['status']:<10} {t_in:<10} {row['method']}"
        )


if __name__ == "__main__":
    print_attendance()
