# VisionAttend

**Real-time facial recognition attendance management system**  
Author: **Surya**

VisionAttend is a self-hosted, privacy-first classroom attendance platform built with **Flask**, **MediaPipe Tasks**, **DeepFace (ArcFace)**, **OpenCV**, **NumPy**, and **SQLite** (WAL mode). Everything runs 100% locally and offline—frames are processed in memory and only 512-dimensional face embeddings, student metadata, settings, and single-day attendance events are persisted in SQLite.

---

## Architecture & Key Capabilities

### 1. Privacy-First Scanning HUD & Compact Verified Card (`/recognize`)
- **Zero Pre-Verification Identity Leak**: While analyzing, debouncing, or verifying liveness (`scanning`, `blink_required`, `unknown`), `/api/recognize/frame` omits `name`, `roll_no`, `branch`, and `person` completely and returns only neutral `display_label` strings (`"Scanning..."`, `"Verifying... Blink to confirm"`, `"Unrecognized"`).
- **Compact Verified Card & Fullscreen Kiosk**: Once verified (`marked` or `already_marked`), a compact card appears on the video viewport for 3.5 seconds showing **Name**, **Roll No • Branch**, and **`Attendance Marked ✓`** (emerald) or **`Already Marked (HH:MM)`** (cyan). Press `F` to toggle Fullscreen Kiosk Mode.

### 2. Student Registration & Searchable Re-Image Studio (`/enroll`)
- **New Student Registration**: Requires **Name**, unique uppercase **Roll No**, and **Branch** (`CSD`, `CSM`, `CSE`, `MECH`, `ECE`) via pill radio selectors, with ~0.4s pose auto-capture (`Space` manual capture fallback) and **Upload Photo** support.
- **Re-Image Existing Student**: Instant debounced search (`GET /api/roster?q=...`) by **Roll No** or **Name** locks in the student's profile automatically. Choose **Add Poses** or **Replace All Poses** (atomic SQLite transaction triggered only after capture succeeds, followed by automatic `EmbeddingCache` invalidation). Supports deep-linking via `/enroll?reimage=<person_id>`.

### 3. Exact 9:30 AM Cutoff, Single-Day Lock & Admin Overrides (`src/database.py`)
- **Exact 9:30 AM Cutoff**: `work_start_time = "09:30"` and `late_grace_minutes = 0` by default (`<= 09:30:00` → `Present`; `>= 09:30:01` → `Late`), editable in **Settings**.
- **Single-Attendance-Per-Day Lock**: Enforced via `idx_attendance_unique_day(person_id, date)`, `threading.Lock()`, and `INSERT OR IGNORE` (`checkout_enabled = false` default).
- **Admin Status & Reason Audit Trail**: Click **Waive Late** / **Edit Status** on any row in **Arrivals Log** (`PUT /api/attendance/<id>`) to switch between `Present`, `Late`, and `Excused` with one-click reason chips (`Bus Delay`, `Medical`, `Faculty Permission`, `Official Event`, `Technical Issue`) or custom notes—preserving `original_status`, `override_reason`, and `updated_at` in the UI, Print/PDF report, and CSV exports (`Roll No,Name,Branch,Date,Time,Status,Original Status,Reason,Method`).

### 4. Performance-Optimized Offline Architecture
- **Shared Cached Static Assets**: Local `/static/css/app.css` and `/static/js/app.js` with `SEND_FILE_MAX_AGE_DEFAULT = 86400` and zero external CDNs.
- **Client & Server Speedups**: Client-side `640px` max-width / `0.78` JPEG frame compression, `requestAnimationFrame` canvas HUD, `480px` downscaled MediaPipe detection with full-res cropping, LAB CLAHE lighting normalization, contiguous `(M, 512)` vectorized NumPy matching, 1-frame fast-track confirmation (`<= 0.42`), `2.5s` verified-track skip cooldown, and SQLite WAL mode + `idx_attendance_date` / `idx_people_branch` indexes.

### 5. Classroom Dashboard & Student History (`/`)
- **Date Navigator & Branch Filters**: `< Prev | Date Picker | Next > | Today` controls, `All | CSD | CSM | CSE | MECH | ECE` filter bar, and live SQLite branch breakdown chips.
- **Student Attendance History Modal**: Click any student's Name or Roll No (`GET /api/roster/<person_id>/history`) to view attendance percentages, status counts, chronological history with override reasons, and a direct **Re-Image Poses** shortcut.

---

## Launching VisionAttend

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
