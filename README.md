# Smart Attendance System

A local Flask dashboard and Tkinter student registration tool for managing departments, classes, class rosters, subjects, timetables, lecturer access, and attendance reports. Runtime data is shared under `dataset/` by default.

## Current capabilities

- Principal setup and sign-in, HOD and lecturer accounts, department and class management, class rosters, subjects, lecturer assignments, timetable import, and attendance reports.
- Class roster registration uses the existing Tkinter Student Manager on the computer running Flask. Web classes are synchronized to its legacy class selector.
- The Student Manager captures face features using the YuNet and SFace models, and uses `models/face_landmarker.task` for liveness checks in its camera attendance workflow.
- Timetable scheduling is checked every 15 seconds while `app.py` is running. It can create a session for a timetable slot within a 30-minute catch-up window.
- Parent absence alerts are optional and require Twilio environment configuration.
- CSV, Excel, and PDF exports are supported for class and session reports.

## Attendance camera workflows

Web class attendance launches `class_attendance_web.py` with the selected class roster. The legacy **Open attendance window** action launches `class_attendance.py`, which lets staff choose a desktop class and subject and then opens the same camera workflow. Both use enrolled face features, require the active liveness check, and write attendance to their respective SQLite session tables. Press **Q** or **Esc** to finish a session. Timetable sessions are also launched by the scheduler while the app is running.

## Requirements and setup (Windows)

Python 3.10 or later with Tkinter is recommended. The models folder in this working copy contains the required YuNet and SFace ONNX files and the MediaPipe Face Landmarker task file. Keep these files in `models/` when installing from a source copy.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000/setup` to create the first Principal account. Use `start_dashboard.bat` to launch the dashboard without a persistent console window; its log is written under `dataset/launch_logs/`.

The app binds to `127.0.0.1:5000`. Keep it running for timetable scheduling. Camera access is local to the computer running a desktop workflow; the browser does not remotely provide camera access to the server.

## Timetable format

Import CSV or XLSX with these required headers (case-insensitive):

```text
day,subject_code,subject,start_time,end_time,section,room
Monday,21CS43,Data Structures,09:00,10:00,CSE-A,Room 101
```

The `section` value must identify a class code or an unambiguous section label. Overlapping entries for the same class and day are rejected. `sample_timetable.csv` is an example.

## Optional parent alerts

Set `PARENT_NOTIFY_CHANNEL=sms` or `whatsapp`, `TWILIO_ACCOUNT_SID`, and `TWILIO_AUTH_TOKEN`. SMS also needs `TWILIO_SMS_FROM`; WhatsApp needs `TWILIO_WHATSAPP_FROM` and `TWILIO_WHATSAPP_CONTENT_SID` for an approved template. Alerts are processed after a session completes. Failed deliveries are logged and are not automatically retried.

## Data and privacy

`SMART_ATTENDANCE_DATA_DIR` can set a different runtime data directory. Both the Flask app and desktop tools use it. The main databases are `dashboard_admin.db` and `smart_attendance.db`; face features, attendance records, and logs are also stored there. Runtime databases and biometric data are excluded from source control. Back up local data securely and do not publish student biometrics, populated databases, or attendance records.

Absent status shown in web session reports may be derived from assigned students without a Present record; it is not necessarily stored as a separate attendance row. Review reports before treating them as official records. Liveness checks are heuristic and do not guarantee detection of sophisticated spoofing. Follow applicable privacy, consent, and institutional policies when handling biometric data.

## Project files

- `app.py` — Flask routes, authentication, scheduler, and reporting.
- `student_manager.py` — Tkinter student and face registration tool.
- `class_attendance.py` — legacy desktop class and subject selector.
- `class_attendance_web.py` — webcam recognition and attendance writer for web and legacy sessions.
- `database.py` — legacy desktop SQLite schema.
- `camera_utils.py`, `liveness.py` — camera access and liveness checks.
- `data_paths.py`, `constants.py` — shared paths and configuration.
- `templates/`, `static/` — dashboard UI.
- `models/` — YuNet, SFace, and Face Landmarker models.
- `SYSTEM_DESIGN.md` — implementation status and architecture notes.
