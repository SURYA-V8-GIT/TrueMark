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
    print("=" * 82)
    if not rows:
        print("No attendance records logged for this date.")
        return

    print(f"{'Name':<22} {'Status':<10} {'Check-In':<10} {'Check-Out':<10} {'Dur(m)':<8} {'Method'}")
    print("-" * 82)
    for row in rows:
        t_in = datetime.fromisoformat(row["timestamp"]).strftime("%H:%M:%S")
        t_out = (
            datetime.fromisoformat(row["check_out_time"]).strftime("%H:%M:%S")
            if row.get("check_out_time")
            else "-"
        )
        dur = f"{row['duration_minutes']:.1f}" if row.get("duration_minutes") is not None else "-"
        print(
            f"{row['name']:<22} {row['status']:<10} {t_in:<10} {t_out:<10} {dur:<8} {row['method']}"
        )


if __name__ == "__main__":
    print_attendance()
