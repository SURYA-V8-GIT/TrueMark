# VisionAttend

**Real-time facial recognition attendance management system**  
Author: **Surya**

VisionAttend is a self-hosted, privacy-first classroom attendance platform built with **Flask**, **MediaPipe Tasks**, **DeepFace (ArcFace)**, **OpenCV**, **NumPy**, and **SQLite**. Everything runs locally on your machine—frames are processed in memory and only 512-dimensional face embeddings, student metadata, settings, and single-day attendance events are persisted in SQLite.

---

## Architecture & Key Capabilities

### 1. Privacy-First Scanning HUD & On-Camera Verified Card (`/recognize`)
- **Zero Pre-Verification Identity Leak**: While analyzing a face, debouncing, or waiting for liveness verification (`scanning`, `pending`, `blink_required`, `unknown`), `/api/recognize/frame` omits `name`, `roll_no`, `branch`, and `person` completely and returns only neutral status labels (`"Scanning..."`, `"Verifying... Blink to confirm"`, `"Unrecognized"`).
- **Compact Verified Card Overlay**: Once identity and liveness are confirmed (`marked` or `already_marked`), a compact card renders directly on the camera viewport for ~3.5 seconds showing **Name**, **Roll No • Branch**, and **`Attendance Marked ✓`** (emerald) or **`Already Marked (HH:MM)`** (cyan).

### 2. Student Registration & Quick Roster Editing (`/enroll` & `/`)
- **Required Student Fields**: Registration requires **Student Name**, unique uppercase **Roll No**, and **Branch** via selectable pill radio buttons (`CSD`, `CSM`, `CSE`, `MECH`, `ECE`).
- **Auto-Capture Guided Poses**: Guided 5-pose enrollment (`straight`, `left`, `right`, `chin_up`, `chin_down`) auto-captures after a ~0.4s pose hold with a manual **Capture Now** fallback on every pose, plus **Upload Photo** support.
- **Dashboard Roster Editor**: Click **Edit** on any student in **Enrolled Roster** (`PUT /api/roster/<person_id>`) to update Name, Roll No, or Branch without re-capturing face embeddings.

### 3. Single-Attendance-Per-Day Lock (`src/database.py`)
- **Database + Thread-Safe Protection**: Enforces a unique SQLite index (`idx_attendance_unique_day(person_id, date)`) with startup deduplication (keeping the earliest scan), `threading.Lock()`, and `INSERT OR IGNORE` handling so concurrent webcam frames never duplicate attendance.
- **Once-Per-Day Default (`checkout_enabled = false`)**: First confirmed scan marks `Present` or `Late` (`state: "marked"`). Repeat scans on the same date return `state: "already_marked"` with the original `HH:MM` timestamp without modifying the row. (Optional Check-Out mode can still be enabled in Settings.)

### 4. Fast, Frictionless Recognition Pipeline (`src/face_detector.py`, `src/face_embedder.py`, `src/liveness.py`)
- **Downscaled Detection + High-Res Cropping**: Incoming frames are resized to max width `480px` for MediaPipe `FaceDetector` / `FaceLandmarker` inference, then bounding boxes map back to full resolution for sharp ArcFace crops.
- **LAB CLAHE Lighting Normalization**: Automatically normalizes dim (`< 65`) or harsh (`> 210`) face crops via `cv2.createCLAHE` on the L-channel instead of blocking on lighting or close-up distance (only ignoring background noise `< 40px` wide).
- **Vectorized NumPy Matching**: `EmbeddingCache` stores all L2-normalized embeddings in a contiguous `(M, 512)` NumPy matrix and centroids in `(P, 512)`, scoring all students in one matrix-vector dot product.
- **Fast-Track Confirmation & Track Cooldown**: Confirms strong matches (`distance <= 0.42`, `margin >= 0.12`) in **1 frame** (2 consistent frames otherwise), and caches recently verified tracks via IoU for `2.5s` to skip redundant ArcFace passes.
- **Snappy Liveness Verification**: Tuned EAR blink thresholds (`0.225` / `0.245`) plus 8-frame yaw/pitch static-frame detection.

### 5. Classroom Branch Filters, Analytics & Exports (`/`)
- **Branch Filter Bar (`All | CSD | CSM | CSE | MECH | ECE`)**: Filters KPI cards, **Arrivals Log**, **Absent Today**, **Enrolled Roster**, **Trends (Last 7 Days)** SVG chart, **Print / Save PDF**, and CSV exports (`Roll No,Name,Branch,Date,Time,Status,Method`, saved as `visionattend_<BRANCH>_<DATE>.csv` when filtered).
- **Live Branch Breakdown Bar**: Real-time SQLite `present/enrolled` counters per branch.

---

## Launching VisionAttend

```powershell
.\run.ps1
```
or
```bat
run.bat
```
Open **http://127.0.0.1:5000** once the navbar indicator shows **AI Engine Ready**.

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

Run syntax compilation and all isolated unit/API tests (uses temporary SQLite databases and never modifies `data/visionattend.db`):

```powershell
.\.venv\Scripts\python.exe -m compileall -q main.py src tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
