# VisionAttend

**Real-time facial recognition attendance management system**  
Author: **Surya**

VisionAttend is a self-hosted, privacy-first facial recognition attendance platform built with **Flask**, **MediaPipe Tasks**, **DeepFace (ArcFace)**, **OpenCV**, **NumPy**, and **SQLite**. Everything runs locally on your machine—webcam frames are processed in memory and only numeric 512-dimensional face embeddings, settings, and attendance events are persisted in the local database.

---

## Architecture & Key Capabilities

### 1. Real-Time Anti-Spoofing (`src/liveness.py`)
- **Eye Aspect Ratio (EAR) Blink Detection**: Extracts the 6-point left (`[33, 160, 158, 133, 153, 144]`) and right (`[362, 385, 387, 263, 373, 380]`) eyelid landmarks from MediaPipe's 478-point `FaceLandmarker` mesh. Detects a natural blink when EAR drops below `0.21` for 1–4 frames and recovers above `0.25`.
- **Micro-Movement / Pose Variance Guard**: Tracks yaw/pitch variance over a rolling 8-frame window alongside EAR variance; flat zero-variance static images or screen replays remain unverified.
- **Strict Anti-Spoof vs Fast Kiosk Mode**: Persisted in SQLite `settings` (`liveness_required`) and toggleable directly on `/recognize`. In Strict mode, holding up a phone photo or printed picture stops at `"Blink to verify"` and never logs attendance.

### 2. Quality-Gated Enrollment & Centroid-Assisted Matching
- **OpenCV Frame Quality Gate** (`/enroll` & `src/face_detector.py`): Rejects blurry crops (Laplacian variance `< 60.0`), under/over-exposed lighting (mean gray `< 45` or `> 225`), and faces too far from the camera, while exposing live Sharpness, Lighting, Pose Angle, and Face Size meters in the browser.
- **L2-Normalized Embedding Cache & Centroid Matching** (`src/face_embedder.py`): Stores up to 5 pose embeddings per person in SQLite and maintains an epoch-invalidated in-memory cache (`dict[person_id, {embeddings, centroid}]`). Evaluates `min(centroid_distance, min_pose_distance)` while enforcing runner-up margin rejection (`MARGIN_RATIO = 0.15`) and reporting `confidence_pct`.

### 3. Check-In / Check-Out State Machine & Audit Logs (`src/database.py`)
- **Additive Schema Extensions**: Safe `PRAGMA table_info`-guarded migrations add `member_code` & `department` on `people`, `check_out_time`, `duration_minutes`, `status`, `confidence`, `liveness_verified`, & `method` on `attendance`, plus a persisted `settings` table.
- **Smart Scan Lifecycle**:
  - **First scan of day**: Logs `checked_in` as `Present` or `Late` (compared against `work_start_time + late_grace_minutes`).
  - **Rescan within cooldown** (`checkout_cooldown_seconds`, default `60s`): Returns `already_checked_in` with remaining cooldown (no duplicates).
  - **Scan after cooldown**: Updates `check_out_time` and `duration_minutes`, returning `checked_out`.
- **Absentee Detection & Manual Override**: `GET /api/attendance/absent` lists enrolled members without a scan; admins can mark them `Present` or `Excused` via `POST /api/attendance/manual` (`method = "manual"`).

### 4. Multi-Face HUD, Analytics Dashboard & Zero-Lag Warm-Up
- **Multi-Face Live HUD (`/recognize`)**: Processes up to 5 faces per frame with corner-bracket canvas overlays (Emerald = Checked In, Cyan = Checked Out, Amber = Confirming / Blink to verify + live EAR bar, Red = Unknown), live FPS & latency telemetry, real-time side feed, and pure Web Audio API chimes (with Mute toggle).
- **Analytics Dashboard (`/`)**: Live KPI cards, interactive tabs (**Arrivals Log**, **Absent Today**, **Enrolled Roster**, **Trends (Last 7 Days)** rendered with an offline inline SVG chart), live Settings modal, single-day & date-range CSV exports, and **Print / Save PDF Report**.
- **Startup Model Warm-Up**: Initializes MediaPipe detectors and executes a background `ArcFace` warm-up pass at server boot, exposed via `/api/health` and the `"AI Engine Ready"` navbar pill.

---

## Project Structure

```text
VisionAttend/
├── .venv/                         # Isolated Python 3.12 virtual environment
├── main.py                        # Unified launcher & CLI entry point
├── run.ps1                        # One-command PowerShell launcher
├── run.bat                        # One-command Windows Command Prompt launcher
├── requirements.txt               # Verified Python dependencies
├── README.md                      # Project documentation
├── src/
│   ├── __init__.py                # Package metadata
│   ├── config.py                  # Paths, quality/EAR thresholds & setting defaults
│   ├── database.py                # SQLite additive migrations, state machine & queries
│   ├── face_detector.py           # Multi-face MediaPipe detector, pose & quality gate
│   ├── face_embedder.py           # ArcFace embeddings, L2 centroid cache & scoring
│   ├── liveness.py                # Per-session EAR blink & static-spoof verifier
│   ├── model_loader.py            # MediaPipe model downloader
│   ├── camera.py                  # Graceful OpenCV webcam initialization
│   ├── web_app.py                 # Flask dashboard, REST API & model warm-up
│   ├── cli_enroll.py              # Standalone OpenCV & image enrollment
│   ├── cli_recognize.py           # Standalone OpenCV live recognition
│   ├── cli_manage.py              # Roster management & CSV export commands
│   ├── cli_attendance.py          # Terminal attendance viewer
│   └── templates/
│       ├── dashboard.html         # Analytics dashboard, trends SVG, settings & print view
│       ├── enroll.html            # Quality-gated enrollment & roster directory UI
│       └── recognize.html         # Multi-face canvas HUD, EAR bar & audio chimes
├── tests/
│   └── test_visionattend.py       # Isolated unit & Flask API verification suite
├── data/
│   ├── faces/                     # Optional local face image datasets
│   ├── attendance/                # Exported attendance CSV files
│   └── visionattend.db            # Local SQLite database (auto-initialized/migrated)
└── models/
    ├── blaze_face_short_range.tflite
    └── face_landmarker.task       # MediaPipe Tasks weights
```

---

## Launching VisionAttend

Use any of the one-command launchers from the project root:

```powershell
.\run.ps1
```
or
```bat
run.bat
```
Then open **http://127.0.0.1:5000** in your browser. Wait briefly for the navbar badge to turn green (**AI Engine Ready**).

---

## Live Demo Walkthrough

1. **Quality-Gated Enrollment (`/enroll`)**:
   - Enter a member's name (plus optional Member Code & Department) and click **Start Camera**.
   - Watch the live **Sharpness**, **Lighting**, **Pose Angle**, and **Face Size** meters update in real time. Cover the lens or hold too far away to see automatic quality rejection hints, then capture all 5 poses (or upload a photo).
2. **Anti-Spoofing Test (`/recognize`)**:
   - Ensure **Strict Anti-Spoof** is active.
   - Hold up a printed or smartphone photo of an enrolled member: the HUD confirms identity and stays Amber (`Blink to verify` / `Static! Blink to verify`) without logging attendance.
   - Step in front of the camera yourself and blink naturally: the EAR bar dips below `0.21` and recovers, the HUD turns Emerald (`Checked In`), plays the confirmation chime, and adds the entry to the live event feed.
   - Toggle **Fast Kiosk Mode** for instant no-blink check-ins when speed is preferred.
3. **Check-Out Demo**:
   - On `/` click **Settings**, verify `Check-Out Cooldown (Seconds)` (default `60s`), and rescan the same person on `/recognize` after the cooldown expires—the HUD turns Cyan (`Checked Out`) and records stay duration.
4. **Absentee Overrides, Trends & Reports (`/`)**:
   - Open **Absent Today** to mark a missing member `Present` or `Excused` (tagged `Manual` in Arrivals Log for auditability).
   - Switch to **Trends (Last 7 Days)** to inspect the offline SVG daily chart.
   - Click **Export Day CSV**, **Export Range CSV**, or **Print / Save PDF**.

---

## CLI Commands

```powershell
.\run.ps1 enroll "Alex Morgan" --code EMP-101 --dept Engineering
.\run.ps1 enroll "Alex Morgan" --image .\data\faces\alex.jpg
.\run.ps1 recognize
.\run.ps1 manage list
.\run.ps1 manage export
.\run.ps1 manage delete "Alex Morgan"
.\run.ps1 attendance
```

---

## Automated Verification Suite

Run all isolated unit and Flask API tests (uses temporary SQLite files and never modifies `data/visionattend.db`):

```powershell
.\.venv\Scripts\python.exe -m compileall -q main.py src tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
