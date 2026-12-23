# Smart Attendance: implementation notes

This document describes the checked-in implementation. It replaces the earlier aspirational specification, which described routes, schemas, dependencies, deployment modes, and files that are not present in this project.

## Components

- `app.py` is a local Flask application. It owns the dashboard database, authentication and role checks, class and timetable routes, attendance session/report routes, CSV/Excel/PDF exports, and a background scheduler started by its `__main__` entry point.
- `student_manager.py` is the Tkinter student registration tool. It initializes the legacy database and stores face features. `class_attendance.py` provides the legacy class/subject selector.
- `class_attendance_web.py` runs the local camera session for both web class rosters and legacy desktop sections. It writes records into the corresponding SQLite database and completes or fails the session when the camera workflow ends.
- `database.py` defines the legacy SQLite schema. `data_paths.py` supplies the shared configurable data directory; both databases and the feature store are kept there.
- `camera_utils.py` handles webcam discovery. `liveness.py` implements heuristic active/passive liveness checks using MediaPipe Face Landmarker.
- `templates/` and `static/` contain the Flask interface and styles.

## Runtime data

By default, local state is placed in `dataset/`. Set `SMART_ATTENDANCE_DATA_DIR` to override that directory for the Flask app and desktop tools. The Flask dashboard database is `dashboard_admin.db`; the desktop database is `smart_attendance.db`. Other runtime files include `face_features.json`, attendance records, launch logs, and the Flask secret file. These files contain private operational or biometric information and should remain local and be backed up securely.

The dashboard stores web class memberships and attendance sessions in its own database. The desktop tool maintains its legacy student/class data. The app synchronizes web classes into the desktop selector and links registrations to dashboard classes when it can identify the mapping.

## Attendance and scheduler

The scheduler runs in the Flask process at a 15-second interval and applies a 30-minute timetable catch-up window. It only runs when `app.py` is running. Parent notifications are optional Twilio requests and are processed after eligible sessions complete.

The web class camera launcher and the legacy desktop selector both use `class_attendance_web.py`. It restricts matches to the class/section roster, requires the configured liveness score, records each student once per session, updates web session heartbeats, and marks sessions completed on **Q**, **Esc**, or scheduled timeout. Camera/model errors fail the session and are written to the launch log.

## Models and dependencies

The working tree contains:

- `models/face_detection_yunet_2023mar.onnx` — YuNet face detector.
- `models/face_recognition_sface_2021dec.onnx` — SFace face recognizer.
- `models/face_landmarker.task` — MediaPipe Face Landmarker used by `liveness.py`.

Attendance recognition uses the configured cosine similarity threshold in `constants.py`. The active liveness challenge currently requires an eye blink; its combined score is heuristic rather than a certified presentation-attack defense.

Install the Python dependencies listed in `requirements.txt`. Camera workflows also need a working webcam and OS permission. The liveness score is heuristic, not a certified presentation-attack defense.

## Local server and security

Running `python app.py` binds Flask to `127.0.0.1:5000` with debug mode disabled. The application creates a persistent local secret in the configured data directory unless `SMART_ATTENDANCE_SECRET` is set. The app includes session-bound CSRF checks and role-based route checks. The checked-in configuration is for local use; it is not a production deployment profile.

## Source of truth

For exact route behavior, database migrations, and current field names, inspect `app.py` and `database.py`. This document is a high-level map; it intentionally does not promise unimplemented production features or list speculative API endpoints.
