"""Local webcam attendance for a web class session or legacy desktop section."""
import argparse
from contextlib import contextmanager
import json
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from constants import GRACE_MINUTES, LIVENESS_PASS_THRESHOLD, RECOGNITION_THRESHOLD
from data_paths import DATA_DIR
from liveness import LivenessChallenge

BASE_DIR = Path(__file__).resolve().parent
FEATURES_FILE = DATA_DIR / "face_features.json"
WEB_DB = DATA_DIR / "dashboard_admin.db"
LEGACY_DB = DATA_DIR / "smart_attendance.db"
DETECTOR = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
RECOGNIZER = BASE_DIR / "models" / "face_recognition_sface_2021dec.onnx"


@contextmanager
def open_db(path):
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=10000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def load_features(rolls):
    if not FEATURES_FILE.is_file():
        raise FileNotFoundError(f"Face feature store not found: {FEATURES_FILE}")
    data = json.loads(FEATURES_FILE.read_text(encoding="utf-8"))
    features = {}
    for roll in rolls:
        record = data.get(roll, {})
        vector = np.asarray(record.get("feature", []), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector)) if vector.size else 0.0
        if norm > 1e-8:
            features[roll] = vector / norm
    return features


def web_session(session_id, class_id):
    with open_db(WEB_DB) as conn:
        row = conn.execute("""SELECT a.*,c.class_code,s.name AS subject_name
            FROM attendance_sessions a JOIN classes c ON c.id=a.class_id
            JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id
            WHERE a.id=? AND a.class_id=?""", (session_id, class_id)).fetchone()
        if not row:
            raise ValueError("Attendance session does not belong to the requested class.")
        rolls = [r[0] for r in conn.execute(
            "SELECT roll FROM class_students WHERE class_id=? ORDER BY roll", (class_id,))]
    return dict(row), rolls


def legacy_session(session_id, section_id):
    with open_db(LEGACY_DB) as conn:
        row = conn.execute("""SELECT a.*,sec.name AS class_code
            FROM attendance_sessions a JOIN sections sec ON sec.id=a.section_id
            WHERE a.id=? AND a.section_id=?""", (session_id, section_id)).fetchone()
        if not row:
            raise ValueError("Attendance session does not belong to the requested section.")
        rolls = [r[0] for r in conn.execute("""SELECT roll_number FROM students
            WHERE section_id=? AND is_active=1 ORDER BY roll_number""", (section_id,))]
    return dict(row), rolls


def mark_web(session_id, roll, name, status):
    now = datetime.now().isoformat(timespec="seconds")
    with open_db(WEB_DB) as conn:
        conn.execute("""INSERT OR IGNORE INTO attendance_records
            (session_id,roll,student_name,status,marked_at) VALUES(?,?,?,?,?)""",
            (session_id, roll, name, status, now))
        conn.execute("UPDATE attendance_sessions SET heartbeat_at=? WHERE id=?", (now, session_id))


def mark_legacy(session_id, roll, status):
    now = datetime.now().isoformat(timespec="seconds")
    with open_db(LEGACY_DB) as conn:
        student = conn.execute("SELECT id FROM students WHERE roll_number=? AND is_active=1", (roll,)).fetchone()
        if student:
            conn.execute("""INSERT OR IGNORE INTO attendance_records
                (session_id,student_id,status,marked_at) VALUES(?,?,?,?)""",
                (session_id, student[0], status, now))
        conn.execute("UPDATE attendance_sessions SET status='running' WHERE id=?", (session_id,))


def finish_web(session_id, success):
    now = datetime.now().isoformat(timespec="seconds")
    with open_db(WEB_DB) as conn:
        conn.execute("""UPDATE attendance_sessions SET status=?,completed_at=?,heartbeat_at=?,
            process_id=NULL,locked=? WHERE id=?""",
            ("completed" if success else "failed", now, now, int(success), session_id))


def finish_legacy(session_id, success):
    with open_db(LEGACY_DB) as conn:
        conn.execute("UPDATE attendance_sessions SET status=? WHERE id=?",
                     ("completed" if success else "failed", session_id))


def run_camera(session, rolls, mode, session_id, subject_name=""):
    missing = [str(path) for path in (DETECTOR, RECOGNIZER) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing face model(s): " + ", ".join(missing))
    features = load_features(rolls)
    if not features:
        raise ValueError("No enrolled face features were found for students assigned to this class.")

    detector = cv2.FaceDetectorYN_create(str(DETECTOR), "", (320, 320), 0.8, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF_create(str(RECOGNIZER), "")
    names = {}
    if mode == "web":
        face_data = json.loads(FEATURES_FILE.read_text(encoding="utf-8"))
        names = {roll: str(face_data.get(roll, {}).get("name") or roll) for roll in rolls}
    else:
        with open_db(LEGACY_DB) as conn:
            names = {row["roll_number"]: row["full_name"] for row in conn.execute(
                "SELECT roll_number,full_name FROM students WHERE is_active=1")}
    from camera_utils import open_camera
    camera = open_camera(cv2)
    challenge = None
    challenge_roll = None
    last_heartbeat = 0.0
    successful = False
    session_day = date.fromisoformat(session["session_date"])
    start_time = datetime.strptime(session["start_time"], "%H:%M").time()
    late_after = datetime.combine(session_day, start_time) + timedelta(minutes=GRACE_MINUTES)
    end_at = datetime.combine(session_day, datetime.strptime(session["end_time"], "%H:%M").time())
    if end_at <= datetime.combine(session_day, start_time):
        end_at += timedelta(days=1)
    deadline = end_at + timedelta(minutes=GRACE_MINUTES)
    title = f"Attendance - {session['class_code']} - {subject_name or session.get('subject_name', '')}"
    try:
        while datetime.now() <= deadline:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("Could not read a frame from the webcam.")
            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, detected = detector.detect(frame)
            message = "Face the camera; press Q or Esc to finish"
            if detected is not None and len(detected) == 1:
                face = detected[0]
                aligned = recognizer.alignCrop(frame, face)
                embedding = recognizer.feature(aligned).reshape(-1).astype(np.float32)
                norm = float(np.linalg.norm(embedding))
                if norm > 1e-8:
                    embedding /= norm
                    matches = [(float(np.dot(embedding, vector)), roll) for roll, vector in features.items()]
                    score, roll = max(matches, default=(0.0, ""))
                    if score >= RECOGNITION_THRESHOLD:
                        if mode == "web":
                            with open_db(WEB_DB) as conn:
                                already = conn.execute("SELECT 1 FROM attendance_records WHERE session_id=? AND roll=?", (session_id, roll)).fetchone()
                            name = names.get(roll, roll)
                        else:
                            with open_db(LEGACY_DB) as conn:
                                already = conn.execute("SELECT 1 FROM attendance_records ar JOIN students st ON st.id=ar.student_id WHERE ar.session_id=? AND st.roll_number=?", (session_id, roll)).fetchone()
                            name = names.get(roll, roll)
                        x, y, w, h = map(int, face[:4])
                        if already:
                            message = f"{name} ({roll}) already marked"
                            challenge = None
                            challenge_roll = None
                        else:
                            if challenge_roll != roll:
                                challenge = LivenessChallenge()
                                challenge_roll = roll
                            passed, message = challenge.update(frame, face)
                            message = f"{name} ({roll}): {message}"
                            if passed and challenge.score >= LIVENESS_PASS_THRESHOLD:
                                status = "Present" if datetime.now() <= late_after else "Late"
                                if mode == "web":
                                    mark_web(session_id, roll, name, status)
                                else:
                                    mark_legacy(session_id, roll, status)
                                message = f"Marked {name} ({roll}) {status}"
                                challenge = None
                                challenge_roll = None
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 220, 0), 2)
                    else:
                        challenge = None
                        challenge_roll = None
                        message = f"Face not recognized ({score:.2f})"
                else:
                    challenge = None
                    challenge_roll = None
            elif detected is not None and len(detected) > 1:
                challenge = None
                challenge_roll = None
                message = "Only one person should be in frame"
            else:
                challenge = None
                challenge_roll = None

            cv2.putText(frame, message[:110], (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "Q / Esc: finish session", (18, height - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(title, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                successful = True
                break
            if mode == "web" and time.monotonic() - last_heartbeat >= 5:
                with open_db(WEB_DB) as conn:
                    conn.execute("UPDATE attendance_sessions SET heartbeat_at=? WHERE id=?",
                                 (datetime.now().isoformat(timespec="seconds"), session_id))
                last_heartbeat = time.monotonic()
        else:
            successful = True
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if mode == "web":
            finish_web(session_id, successful)
        else:
            finish_legacy(session_id, successful)
    return successful


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-id", type=int)
    parser.add_argument("--class-id", type=int)
    parser.add_argument("--legacy-session-id", type=int)
    parser.add_argument("--legacy-section-id", type=int)
    args = parser.parse_args()
    try:
        if args.session_id and args.class_id:
            session, rolls = web_session(args.session_id, args.class_id)
            run_camera(session, rolls, "web", args.session_id)
        elif args.legacy_session_id and args.legacy_section_id:
            session, rolls = legacy_session(args.legacy_session_id, args.legacy_section_id)
            run_camera(session, rolls, "legacy", args.legacy_session_id, session["subject"])
        else:
            parser.error("provide either --session-id and --class-id or legacy session arguments")
    except Exception as exc:
        if args.session_id:
            finish_web(args.session_id, False)
        elif args.legacy_session_id:
            finish_legacy(args.legacy_session_id, False)
        print(f"Attendance camera failed: {exc}", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
