# Smart Attendance: implementation notes

This document describes the checked-in implementation. It replaces the earlier aspirational specification, which described routes, schemas, dependencies, deployment modes, and files that are not present in this project.

## Components

- `app.py` is a local Flask application. It owns the dashboard database, authentication and role checks, class and timetable routes, attendance session/report routes, CSV/Excel/PDF exports, and a background scheduler started by its `__main__` entry point.
- `student_manager.py` is the Tkinter desktop tool. It initializes the legacy database, registers students, stores face features, and includes legacy attendance workflows.
- `database.py` defines the legacy SQLite schema. `data_paths.py` supplies the shared configurable data directory; both databases and the feature store are kept there.
- `camera_utils.py` handles webcam discovery. `liveness.py` implements heuristic active/passive liveness checks using MediaPipe Face Landmarker.
- `templates/` and `static/` contain the Flask interface and styles.

## Runtime data

By default, local state is placed in `dataset/`. Set `SMART_ATTENDANCE_DATA_DIR` to override that directory for the Flask app and desktop tools. The Flask dashboard database is `dashboard_admin.db`; the desktop database is `smart_attendance.db`. Other runtime files include `face_features.json`, attendance records, launch logs, and the Flask secret file. These files contain private operational or biometric information and should remain local and be backed up securely.

The dashboard stores web class memberships and attendance sessions in its own database. The desktop tool maintains its legacy student/class data. The app synchronizes web classes into the desktop selector and links registrations to dashboard classes when it can identify the mapping.

## Attendance and scheduler

The scheduler runs in the Flask process at a 15-second interval and applies a 30-minute timetable catch-up window. It only runs when `app.py` is running. Parent notifications are optional Twilio requests and are processed after eligible sessions complete.

**Known blocker:** `app.py` calls `launch_class_attendance()` for web class sessions, and that function requires `class_attendance_web.py`. The required file is absent. Therefore the web class camera attendance flow cannot currently start, even though session, report, and export routes are implemented. The Tkinter desktop attendance workflow is separate and remains available. Do not interpret the web launcher or scheduler as a working camera attendance path until the missing program is restored and integrated.

## Models and dependencies

The working tree contains:

- `models/face_detection_yunet_2023mar.onnx` — YuNet face detector.
- `models/face_recognition_sface_2021dec.onnx` — SFace face recognizer.
- `models/face_landmarker.task` — MediaPipe Face Landmarker used by `liveness.py`.

Install the Python dependencies listed in `requirements.txt`. Camera workflows also need a working webcam and OS permission. The liveness score is heuristic, not a certified presentation-attack defense.

## Local server and security

Running `python app.py` binds Flask to `127.0.0.1:5000` with debug mode disabled. The application creates a persistent local secret in the configured data directory unless `SMART_ATTENDANCE_SECRET` is set. The app includes session-bound CSRF checks and role-based route checks. The checked-in configuration is for local use; it is not a production deployment profile.

## Source of truth

For exact route behavior, database migrations, and current field names, inspect `app.py` and `database.py`. This document is a high-level map; it intentionally does not promise unimplemented production features or list speculative API endpoints.
