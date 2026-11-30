"""
VisionAttend — Main Application Launcher & CLI Entry Point.

Author: Surya
Description: Real-time facial recognition attendance management system.

Usage:
    python main.py                        # Start the VisionAttend web dashboard
    python main.py web [--port 5000]      # Start the web dashboard on a custom port
    python main.py enroll "Full Name"     # Guided OpenCV webcam enrollment
    python main.py enroll "Full Name" --image path/to/face.jpg
    python main.py recognize              # Standalone OpenCV live recognition
    python main.py manage list            # List enrolled members
    python main.py manage delete "Name"   # Delete one enrolled member
    python main.py manage export          # Export today's attendance to CSV
    python main.py manage wipe            # Reset database & exports
    python main.py attendance             # Print today's attendance log
    python main.py setup-models           # Download required MediaPipe models
"""

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

from src import database as db
from src.config import APP_AUTHOR, APP_NAME, APP_TAGLINE, DEFAULT_HOST, DEFAULT_PORT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visionattend",
        description=f"{APP_NAME} — {APP_TAGLINE} (Author: {APP_AUTHOR})",
    )
    subparsers = parser.add_subparsers(dest="command")

    web_cmd = subparsers.add_parser("web", help="Launch the VisionAttend web dashboard (default)")
    web_cmd.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    web_cmd.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    web_cmd.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    web_cmd.add_argument("--open", action="store_true", help="Open the dashboard automatically in a browser")

    enroll_cmd = subparsers.add_parser("enroll", help="Enroll a student via webcam or image file")
    enroll_cmd.add_argument("name", help="Full name of the student to enroll")
    enroll_cmd.add_argument("--image", type=Path, default=None, help="Optional image file to enroll instead of webcam")
    enroll_cmd.add_argument("--pose", default="straight", help="Pose label when enrolling from --image")
    enroll_cmd.add_argument("--roll-no", "--code", dest="roll_no", default="", help="Student Roll No (normalized to uppercase)")
    enroll_cmd.add_argument("--branch", "--dept", dest="branch", default="", help="Student branch (CSD, CSM, CSE, MECH, ECE)")
    enroll_cmd.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")

    rec_cmd = subparsers.add_parser("recognize", help="Run standalone OpenCV live recognition")
    rec_cmd.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")

    manage_cmd = subparsers.add_parser("manage", help="Manage enrolled members and CSV exports")
    manage_cmd.add_argument("manage_args", nargs=argparse.REMAINDER, help="list | delete <name> | wipe | export [date]")

    att_cmd = subparsers.add_parser("attendance", help="Display attendance log in the terminal")
    att_cmd.add_argument("--date", default=None, help="Date in YYYY-MM-DD format (default: today)")

    subparsers.add_parser("setup-models", help="Download required MediaPipe face models")
    subparsers.add_parser("init-db", help="Initialize the local SQLite database and data folders")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in (None, "web"):
        from src.web_app import run_server

        host = getattr(args, "host", DEFAULT_HOST)
        port = getattr(args, "port", DEFAULT_PORT)
        debug = getattr(args, "debug", False)
        open_browser = getattr(args, "open", False)
        if open_browser:
            threading.Timer(1.2, lambda: webbrowser.open(f"http://{host}:{port}")).start()
        run_server(host=host, port=port, debug=debug)
        return 0

    if args.command == "enroll":
        from src.cli_enroll import enroll_image, enroll_webcam

        if args.image is not None:
            ok = enroll_image(
                args.name,
                args.image,
                pose_label=args.pose,
                roll_no=args.roll_no,
                branch=args.branch,
            )
        else:
            ok = enroll_webcam(
                args.name,
                camera_index=args.camera,
                roll_no=args.roll_no,
                branch=args.branch,
            )
        return 0 if ok else 1

    if args.command == "recognize":
        from src.cli_recognize import run_recognition

        run_recognition(camera_index=args.camera)
        return 0

    if args.command == "manage":
        from src.cli_manage import run_manage

        return run_manage(args.manage_args)

    if args.command == "attendance":
        from src.cli_attendance import print_attendance

        print_attendance(date_str=args.date)
        return 0

    if args.command == "setup-models":
        from src.model_loader import download_models

        db.init_db()
        download_models()
        return 0

    if args.command == "init-db":
        db.init_db()
        print(f"[{APP_NAME}] Database and data directories initialized.")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
