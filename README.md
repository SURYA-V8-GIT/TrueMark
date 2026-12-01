# TrueMark

**Real-time facial recognition attendance management system**  
Author: **Surya**

TrueMark is a self-hosted, privacy-first classroom attendance platform built with **Flask**, **MediaPipe Tasks**, **DeepFace (ArcFace)**, **OpenCV**, **NumPy**, and **SQLite** (WAL mode). Everything runs 100% locally and offline—frames are processed in memory and only 512-dimensional face embeddings, student metadata, settings, spoof audit logs, and single-day attendance events are persisted in SQLite (`data/truemark.db`).

---

## Architecture & Key Capabilities

### 1. Mobile Screen & Photo Anti-Spoofing Shield (`src/spoof_detector.py` + `src/liveness.py`)
- **4-Signal Passive Presentation Attack Detection**: Runs **before** ArcFace matching in both Strict Anti-Spoof and Fast Kiosk modes:
  1. **Phone Bezel & Backlit Frame Detection**: Inspects a 55%-expanded bounding box for paired backlit rectangular bezels around the face.
  2. **2D FFT Moiré Analysis**: Uses a 2D Hanning window (`128×128`) and annular spectral prominence (`12–56 px`) to spot periodic OLED/LCD subpixel patterns.
  3. **Screen Glare, Blue Cast & Chroma Anomalies**: Masks eyeglass regions around MediaPipe eye landmarks (zero glasses false positives) and detects non-eye specular glare patches, cool backlight cast, chroma compression, and texture flatness.
  4. **3D Z-Depth Relief & Planar Motion Check**: Checks normalized nose-to-cheek 3D z-relief alongside 12-anchor `estimateAffinePartial2D` parallax and outer-ring optical flow sync.
- **Randomized Live Micro-Challenge**: Strict Anti-Spoof and borderline frames require either a natural **EAR blink** or a `>= 10°` **head-turn**, randomized per track session to defeat static photos and pre-recorded blinking videos.
- **Pre-Verification Spoof Block & Debounced Audit**: Blocked frames return `state: "spoof_blocked"` with zero identity exposure, display red HUD framing + double-buzz alert tone, never invoke `process_attendance_scan`, and log once per 10s per track into SQLite `spoof_logs`.

### 2. Privacy-First Scanning HUD & Compact Verified Card (`/recognize`)
- **Zero Pre-Verification Identity Leak**: While analyzing, debouncing, blocking spoofs, or running live challenges (`scanning`, `blink_required`, `unknown`, `spoof_blocked`), `/api/recognize/frame` omits `name`, `roll_no`, `branch`, and `person` completely and returns only neutral status labels.
- **Compact Verified Card & Fullscreen Kiosk**: Once verified (`marked` or `already_marked`), a compact card appears on the video viewport for 3.5 seconds showing **Name**, **Roll No • Branch**, and **`Attendance Marked ✓`** (emerald) or **`Already Marked (HH:MM)`** (cyan). Press `F` to toggle Fullscreen Kiosk Mode.

### 3. Student Registration, Auto-Reset & Re-Image Studio (`/enroll`)
- **New Student Registration**: Requires **Name**, unique uppercase **Roll No**, and **Branch** (`CSD`, `CSM`, `CSE`, `MECH`, `ECE`) via pill radio selectors, with ~0.4s pose auto-capture (`Space` manual capture fallback) and **Upload Photo** support.
- **Auto-Reset Between Students**: Completing all 5 guided poses or a photo upload displays a confirmation toast, resets form inputs/radios/pose steps cleanly, focuses the next entry field, refreshes the **Enrolled Directory**, and keeps any active webcam stream paused until the next student's profile is entered.
- **Re-Image Existing Student**: Instant debounced search (`GET /api/roster?q=...`) by **Roll No** or **Name** locks in the student's profile automatically. Choose **Add Poses** or **Replace All Poses** (atomic SQLite transaction triggered only after capture succeeds, followed by automatic `EmbeddingCache` invalidation). Supports deep-linking via `/enroll?reimage=<person_id>`.

### 4. Exact 9:30 AM Cutoff, Native Excel Export & Real-Time Cross-Tab Sync
- **Exact 9:30 AM Cutoff & Single-Day Lock**: `work_start_time = "09:30"` and `late_grace_minutes = 0` by default (`<= 09:30:00` → `Present`; `>= 09:30:01` → `Late`), enforced with `idx_attendance_unique_day(person_id, date)`.
- **Admin Status & Reason Audit Trail**: Edit any arrival (`PUT /api/attendance/<id>`) between `Present`, `Late`, and `Excused` with quick reason chips (`Bus Delay`, `Medical`, `Faculty Permission`, `Official Event`, `Technical Issue`).
- **Native Excel (`.xlsx`) & UTF-8 BOM CSV Export (`src/excel_export.py`)**: Zero-dependency OpenXML `.xlsx` generator (`?format=xlsx`) sets explicit column widths (`Roll No`: 16, `Name`: 24, `Branch`: 10, `Date`: 15, `Time`: 13, `Status`: 12, `Original Status`: 16, `Reason`: 28, `Method`: 11) so dates and leading-zero roll numbers never truncate to `######`. CSV exports (`?format=csv`) emit UTF-8 with BOM (`utf-8-sig`) and backfill any missing dates.
- **Real-Time Cross-Tab Sync**: SQLite WAL commits + `_cache_epoch` invalidation pair with `BroadcastChannel('truemark_sync')` in `window.TM` (`src/static/js/app.js`) so open tabs stay synchronized instantaneously, backed by automatic `?v=` static asset cache-busting.

### 5. Classroom Dashboard & Student History (`/`)
- **Date Navigator, Branch Filters & Blocked Attempts Tab**: `< Prev | Date Picker | Next > | Today` controls, `All | CSD | CSM | CSE | MECH | ECE` filter bar, **Arrivals Log**, **Absent**, **Enrolled Roster**, **7-Day Trends**, **Blocked Attempts** audit tab, **Student Attendance History** modal, and **Official Attendance Register** print view.

---

## Project Layout

```text
TrueMark/
├── main.py                              # CLI & web entrypoint
├── run.ps1 / run.bat                    # One-command local launchers
├── requirements.txt                     # Pinned offline dependencies
├── data/
│   ├── truemark.db                      # SQLite WAL database (auto-migrated)
│   ├── truemark.sqbpro                  # SQLite Browser project
│   ├── faces/                           # Local reference snapshots (optional)
│   └── attendance/truemark_attendance.csv
├── src/
│   ├── config.py                        # Brand constants, paths, thresholds & presets
│   ├── database.py                      # SQLite schema, migrations, analytics & exports
│   ├── excel_export.py                  # Stdlib-only OpenXML (.xlsx) workbook writer
│   ├── face_detector.py                 # MediaPipe BlazeFace + FaceLandmarker + CLAHE
│   ├── face_embedder.py                 # DeepFace ArcFace 512-D vectorized cache
│   ├── liveness.py                      # EAR blink, randomized head-turn & track cache
│   ├── spoof_detector.py                # 4-signal passive mobile screen & photo detector
│   ├── model_loader.py                  # MediaPipe TFLite/Task model setup
│   ├── web_app.py                       # Flask app & REST API
│   ├── cli_enroll.py / cli_recognize.py / cli_manage.py / cli_attendance.py
│   ├── static/css/app.css               # Local dark theme stylesheet
│   ├── static/js/app.js                 # Shared `window.TM` helpers & `truemark_sync`
│   └── templates/                       # `dashboard.html`, `enroll.html`, `recognize.html`
└── tests/
    └── test_truemark.py                 # Isolated unit & API test suite
```

---

## Launching TrueMark

```powershell
.\run.ps1
```
or
```bat
run.bat
```
Open **http://127.0.0.1:5000** once the navbar badge turns green (**AI Engine Ready**).

---

## CLI Commands

```powershell
.\run.ps1 enroll "Alex Morgan" --roll-no 22CS101 --branch CSE
.\run.ps1 enroll "Alex Morgan" --image .\data\faces\alex.jpg --roll-no 22CS101 --branch CSE
.\run.ps1 recognize
.\run.ps1 manage list
.\run.ps1 manage export
.\run.ps1 manage delete "Alex Morgan"
.\run.ps1 attendance
```

---

## Automated Verification Suite

```powershell
.\.venv\Scripts\python.exe -m compileall -q main.py src tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
