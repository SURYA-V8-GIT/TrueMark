# VisionAttend

**Real-time facial recognition attendance management system**  
Author: **Surya**

VisionAttend is a self-hosted, privacy-first facial recognition attendance platform built with **Flask**, **MediaPipe Tasks**, **DeepFace (ArcFace)**, **OpenCV**, and **SQLite**. Everything runs locally on your machine—webcam frames are processed in memory and only numeric 512-dimensional face embeddings and attendance timestamps are stored in the local database.

---

## Overview & Key Features

- **Modern Web Dashboard (`/`)**: Live counters for daily attendance, enrolled roster count, latest scan timestamp, filterable member roster, date-based attendance history, and one-click CSV exports.
- **Biometric Enrollment Studio (`/enroll`)**: Capture five guided head poses (*straight, left, right, chin up, chin down*) directly from your browser webcam—or upload a reference photo—plus inline member renaming and deletion.
- **Live Recognition Session (`/recognize`)**: Real-time webcam scanning with multi-frame confirmation debouncing, runner-up margin rejection (to prevent look-alike mix-ups), automatic 5-minute attendance deduplication, and a 10-minute session timer.
- **Standalone OpenCV CLI Tools**: Run guided head-pose enrollment, desktop OpenCV recognition, roster management, and CSV export directly from the terminal via `main.py`.
- **One-Command Launchers**: Start the application immediately using `run.ps1`, `run.bat`, or `main.py`.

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
│   ├── config.py                  # Dynamic pathlib paths & recognition constants
│   ├── database.py                # SQLite schema, queries, and CSV export
│   ├── face_detector.py           # MediaPipe Tasks FaceDetector & HeadPoseEstimator
│   ├── face_embedder.py           # DeepFace ArcFace embedding & cosine distance
│   ├── model_loader.py            # MediaPipe model downloader
│   ├── camera.py                  # Graceful OpenCV webcam initialization
│   ├── web_app.py                 # Flask dashboard server & REST API
│   ├── cli_enroll.py              # Standalone OpenCV & image enrollment
│   ├── cli_recognize.py           # Standalone OpenCV live recognition
│   ├── cli_manage.py              # Roster management & CSV export commands
│   ├── cli_attendance.py          # Terminal attendance viewer
│   └── templates/
│       ├── dashboard.html         # Live attendance dashboard UI
│       ├── enroll.html            # Enrollment & roster management UI
│       └── recognize.html         # Live webcam recognition UI
├── data/
│   ├── faces/                     # Optional local face image datasets
│   ├── attendance/                # Exported attendance CSV files
│   └── visionattend.db            # Local SQLite database (auto-initialized)
└── models/
    ├── blaze_face_short_range.tflite
    └── face_landmarker.task       # MediaPipe Tasks weights
```

---

## Setup Instructions

VisionAttend uses **Python 3.12** (compatible with `tensorflow==2.17.0`, `tf_keras==2.17.0`, `mediapipe==1.2.3`, and `numpy==1.26.4`).

1. **Create and activate the virtual environment**:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Download face detection & landmark models** *(requires internet once)*:
   ```powershell
   python main.py setup-models
   ```
4. **Initialize local database and folders**:
   ```powershell
   python main.py init-db
   ```

> **Note:** On the very first recognition or enrollment call, DeepFace also caches the `ArcFace` weights locally under your user profile (`~/.deepface/weights/`).

---

## Launching VisionAttend

Use any of the one-command launchers from the project root:

- **PowerShell**:
  ```powershell
  .\run.ps1
  ```
- **Command Prompt / Windows Explorer**:
  ```bat
  run.bat
  ```
- **Direct Virtual Environment Python**:
  ```powershell
  .\.venv\Scripts\python.exe main.py
  ```

Once running, open **http://127.0.0.1:5000** in your browser.

---

## How to Register New Faces

### Option A — Web Enrollment Studio (Recommended)
1. Start VisionAttend and open **http://127.0.0.1:5000/enroll**.
2. Keep **New Member** selected and enter the person's full name.
3. Click **Start Camera** and allow browser webcam access.
4. Capture each of the five guided poses (*straight, left, right, chin up, chin down*).
   - *Tip:* You can also click **Upload Photo** to enroll a clear frontal photo without a webcam, or switch to **Add Poses to Existing** later to record extra lighting/glasses variations.

### Option B — Terminal / OpenCV Enrollment
- **Live guided pose capture**:
  ```powershell
  .\run.ps1 enroll "Alex Morgan"
  ```
- **Enroll from a local image file**:
  ```powershell
  .\run.ps1 enroll "Alex Morgan" --image .\data\faces\alex.jpg
  ```

---

## How to Run the Attendance Tracker

### Option A — Web Live Recognition
1. Open **http://127.0.0.1:5000/recognize**.
2. Grant camera permission when prompted.
3. Look toward the webcam—VisionAttend detects the face, confirms identity across consecutive frames, displays live cosine distance telemetry, and logs attendance automatically (deduplicated once every 5 minutes per person).
4. Return to the **Dashboard** (`/`) to monitor live counts, inspect arrival logs by date, or click **Export CSV** to save `data/attendance/visionattend_attendance_YYYY-MM-DD.csv`.

### Option B — Standalone OpenCV & CLI Commands
- **Desktop webcam tracker** (press `q` to quit):
  ```powershell
  .\run.ps1 recognize
  ```
- **View enrolled roster**:
  ```powershell
  .\run.ps1 manage list
  ```
- **Print today's attendance log**:
  ```powershell
  .\run.ps1 attendance
  ```
- **Export attendance CSV**:
  ```powershell
  .\run.ps1 manage export
  ```
- **Delete one person or reset all data**:
  ```powershell
  .\run.ps1 manage delete "Alex Morgan"
  .\run.ps1 manage wipe
  ```

---

## Configuration & Tuning

- **Thresholds & Debouncing**: Adjust `MARGIN_RATIO`, `RECOGNITION_HISTORY_LEN`, `RECOGNITION_CONFIRM_COUNT`, and `DEDUPE_MINUTES` in `src/config.py`.
- **Embedding Model**: Configured via `MODEL_NAME` in `src/face_embedder.py` (`ArcFace` by default). If you change `MODEL_NAME`, run `.\run.ps1 manage wipe` and re-enroll all members so stored embedding dimensions match.
