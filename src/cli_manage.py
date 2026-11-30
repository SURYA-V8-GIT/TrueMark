"""
CLI roster and attendance data management for VisionAttend.

Usage:
    python main.py manage list
    python main.py manage delete "Full Name"
    python main.py manage wipe
    python main.py manage export [YYYY-MM-DD]
"""

import sys
from typing import Optional

from . import database as db
from .config import APP_NAME


def cmd_list() -> None:
    """Print all enrolled members with embedding counts and 30-day attendance stats."""
    roster = db.get_roster_with_stats()
    if not roster:
        print(f"[{APP_NAME}] No members enrolled.")
        return

    print(f"\n{APP_NAME} - Enrolled Roster")
    print("=" * 84)
    print(f"{'Name':<22} {'Code':<12} {'Dept':<14} {'Poses':<7} {'30d %':<8} Last Seen")
    print("-" * 84)
    for row in roster:
        print(
            f"{row['name']:<22} {(row['member_code'] or '-'):<12} "
            f"{(row['department'] or '-'):<14} {row['embedding_count']:<7} "
            f"{row['attendance_pct_30d']:<7.1f}% {row['last_seen'] or 'never'}"
        )


def cmd_delete(name: str) -> None:
    """Delete one enrolled person and their associated attendance records."""
    if db.delete_person(name):
        print(f"[{APP_NAME}] Deleted '{name}' (embeddings and attendance history removed).")
    else:
        print(f"[{APP_NAME}] No member named '{name}' found. Run `python main.py manage list`.")


def cmd_wipe() -> None:
    """Wipe all enrolled members, embeddings, and attendance logs after confirmation."""
    confirm = input(
        f"[{APP_NAME}] This deletes ALL members and attendance history. Type 'yes' to confirm: "
    )
    if confirm.strip().lower() == "yes":
        db.wipe_all()
        print(f"[{APP_NAME}] Database wiped. Fresh empty schema and CSV headers restored.")
    else:
        print("Cancelled - nothing was deleted.")


def cmd_export(date_str: Optional[str] = None) -> None:
    """Export attendance records for `date_str` (default: today) to data/attendance/."""
    csv_path, count = db.export_attendance_csv(date_str=date_str)
    print(f"[{APP_NAME}] Exported {count} attendance record(s) to {csv_path}")


def run_manage(args: list[str]) -> int:
    """Dispatch `manage` subcommands."""
    db.init_db()
    if not args:
        print(__doc__)
        return 1

    command = args[0]
    if command == "list":
        cmd_list()
        return 0
    if command == "delete":
        if len(args) != 2:
            print('Usage: python main.py manage delete "Full Name"')
            return 1
        cmd_delete(args[1])
        return 0
    if command == "wipe":
        cmd_wipe()
        return 0
    if command == "export":
        cmd_export(args[1] if len(args) > 1 else None)
        return 0

    print(f"Unknown manage command '{command}'.\n")
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(run_manage(sys.argv[1:]))
