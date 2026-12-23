from flask import Flask, render_template, request, Response, redirect, url_for, flash, session, jsonify, send_file
from pathlib import Path
from datetime import datetime, date, timedelta
from functools import wraps
from contextlib import contextmanager
import csv, json, io, os, sqlite3, subprocess, sys, calendar, secrets, time, re
import hmac
from xml.sax.saxutils import escape
from werkzeug.security import generate_password_hash, check_password_hash
from collections import defaultdict
from flask import abort

import psutil

from data_paths import DATA_DIR, ATTENDANCE_DIR

from constants import (
    GRACE_MINUTES,
    RECOGNITION_THRESHOLD,
    LIVENESS_PASS_THRESHOLD,
    SCHEDULER_INTERVAL_SECONDS,
    STALE_SESSION_BUFFER_MINUTES,
)


BASE_DIR = Path(__file__).resolve().parent
FEATURES_FILE = DATA_DIR / "face_features.json"
DASHBOARD_DB = DATA_DIR / "dashboard_admin.db"
LEGACY_ATTENDANCE_DB = DATA_DIR / "smart_attendance.db"

app = Flask(__name__)
# Persist a randomly generated secret locally unless an environment secret is supplied.
SECRET_FILE = DASHBOARD_DB.parent / ".flask_secret"
if os.environ.get("SMART_ATTENDANCE_SECRET"):
    app.secret_key = os.environ["SMART_ATTENDANCE_SECRET"]
else:
    DASHBOARD_DB.parent.mkdir(parents=True, exist_ok=True)
    if not SECRET_FILE.exists():
        SECRET_FILE.write_text(secrets.token_hex(32), encoding="utf-8")
    app.secret_key = SECRET_FILE.read_text(encoding="utf-8").strip()
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True


@app.before_request
def protect_state_changes():
    """Require a session-bound CSRF token on every state-changing web request."""
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        expected = session.get("_csrf_token", "")
        supplied = request.form.get("csrf_token", "") or request.headers.get("X-CSRFToken", "")
        if not expected or not supplied or not hmac.compare_digest(expected, supplied):
            abort(400, description="Invalid or missing CSRF token.")


def csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def password_meets_policy(password):
    """Require six characters with upper/lowercase, a digit, and a symbol."""
    return (
        len(password) >= 6
        and re.search(r"[A-Z]", password) is not None
        and re.search(r"[a-z]", password) is not None
        and re.search(r"[0-9]", password) is not None
        and re.search(r"[^A-Za-z0-9\s]", password) is not None
    )


@app.context_processor
def csrf_context():
    return {"csrf_token": csrf_token}


@contextmanager
def db():
    """Open a short-lived SQLite connection and always close it after the transaction."""
    conn = sqlite3.connect(DASHBOARD_DB, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS student_overrides (
            roll TEXT PRIMARY KEY, display_name TEXT NOT NULL, updated_at TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS pending_students (
            roll TEXT PRIMARY KEY, full_name TEXT NOT NULL, created_at TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT 'Register face using the existing student manager')""")
        conn.execute("""CREATE TABLE IF NOT EXISTS student_contacts (
            roll TEXT PRIMARY KEY, parent_mobile TEXT NOT NULL, updated_at TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS parent_message_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL, roll TEXT NOT NULL,
            channel TEXT NOT NULL, status TEXT NOT NULL, provider_sid TEXT NOT NULL DEFAULT '',
            error TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            UNIQUE(session_id,roll), FOREIGN KEY(session_id) REFERENCES attendance_sessions(id) ON DELETE CASCADE)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('hod','lecturer','principal')),
            display_name TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL, department TEXT)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS institution_profile (
            id INTEGER PRIMARY KEY CHECK(id=1), name TEXT NOT NULL, code TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL)""")
        # Step 1: class records. Subjects, lecturer assignments, and timetable are later steps.
        conn.execute("""CREATE TABLE IF NOT EXISTS classes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            class_code TEXT NOT NULL UNIQUE COLLATE NOCASE,
            department TEXT NOT NULL,
            semester INTEGER NOT NULL CHECK(semester BETWEEN 1 AND 8),
            section TEXT NOT NULL,
            academic_year TEXT NOT NULL,
            semester_start_date TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS departments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT NOT NULL UNIQUE COLLATE NOCASE,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            hod_user_id INTEGER,
            created_at TEXT NOT NULL,
            FOREIGN KEY(hod_user_id) REFERENCES users(id) ON DELETE SET NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS class_students (
            class_id INTEGER NOT NULL,
            roll TEXT NOT NULL,
            assigned_at TEXT NOT NULL,
            PRIMARY KEY(class_id, roll),
            FOREIGN KEY(class_id) REFERENCES classes(id) ON DELETE CASCADE)""")
        # Operational class modules: subjects, timetable, lecturer assignments, and attendance.
        conn.execute("""CREATE TABLE IF NOT EXISTS subjects (
            id INTEGER PRIMARY KEY AUTOINCREMENT, class_id INTEGER NOT NULL,
            code TEXT NOT NULL, name TEXT NOT NULL, created_at TEXT NOT NULL,
            UNIQUE(class_id, code), FOREIGN KEY(class_id) REFERENCES classes(id) ON DELETE CASCADE)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS lecturer_assignments (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, class_id INTEGER NOT NULL,
            subject_id INTEGER, created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY(class_id) REFERENCES classes(id) ON DELETE CASCADE,
            FOREIGN KEY(subject_id) REFERENCES subjects(id) ON DELETE CASCADE)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS timetable_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT, class_id INTEGER NOT NULL, subject_id INTEGER NOT NULL,
            day_of_week TEXT NOT NULL, start_time TEXT NOT NULL, end_time TEXT NOT NULL, room TEXT NOT NULL DEFAULT '',
            is_active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL,
            UNIQUE(class_id, day_of_week, start_time, subject_id),
            FOREIGN KEY(class_id) REFERENCES classes(id) ON DELETE CASCADE,
            FOREIGN KEY(subject_id) REFERENCES subjects(id) ON DELETE CASCADE)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS attendance_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, class_id INTEGER NOT NULL, subject_id INTEGER NOT NULL,
            session_date TEXT NOT NULL, start_time TEXT NOT NULL, end_time TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'scheduled', source_timetable_id INTEGER,
            started_at TEXT, completed_at TEXT, process_id INTEGER, launch_attempts INTEGER NOT NULL DEFAULT 0,
            started_by_user_id INTEGER,
            created_at TEXT NOT NULL,
            heartbeat_at TEXT,          -- updated by camera process to prove liveness
            locked INTEGER NOT NULL DEFAULT 0,  -- 1 = locked after finalization
            UNIQUE(source_timetable_id, session_date),
            FOREIGN KEY(class_id) REFERENCES classes(id) ON DELETE CASCADE,
            FOREIGN KEY(subject_id) REFERENCES subjects(id) ON DELETE RESTRICT,
            FOREIGN KEY(source_timetable_id) REFERENCES timetable_entries(id) ON DELETE SET NULL,
            FOREIGN KEY(started_by_user_id) REFERENCES users(id) ON DELETE SET NULL)""")
        # New: idempotency key to prevent duplicates across timetable re-imports
        # UNIQUE(class_id, subject_id, session_date, start_time) would be ideal but we add via migration below
        conn.execute("""CREATE TABLE IF NOT EXISTS attendance_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL, roll TEXT NOT NULL,
            student_name TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'Present', marked_at TEXT NOT NULL,
            UNIQUE(session_id, roll), FOREIGN KEY(session_id) REFERENCES attendance_sessions(id) ON DELETE CASCADE)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, actor_user_id INTEGER, action TEXT NOT NULL,
            target_type TEXT NOT NULL DEFAULT '', target_id TEXT NOT NULL DEFAULT '', details TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL, FOREIGN KEY(actor_user_id) REFERENCES users(id) ON DELETE SET NULL)""")

        # New tables for improvements
        conn.execute("""CREATE TABLE IF NOT EXISTS system_settings (
            key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '')""")
        conn.execute("""CREATE TABLE IF NOT EXISTS access_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, action TEXT NOT NULL,
            ip TEXT, user_agent TEXT, created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS backup_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL,
            size_bytes INTEGER, status TEXT NOT NULL, created_at TEXT NOT NULL)""")

        session_columns = {row[1] for row in conn.execute("PRAGMA table_info(attendance_sessions)")}
        class_columns = {row[1] for row in conn.execute("PRAGMA table_info(classes)")}
        user_columns = {row[1] for row in conn.execute("PRAGMA table_info(users)")}
        department_columns = {row[1] for row in conn.execute("PRAGMA table_info(departments)")}
        if "department" not in user_columns:
            conn.execute("ALTER TABLE users ADD COLUMN department TEXT")
        if "hod_user_id" not in department_columns:
            conn.execute("ALTER TABLE departments ADD COLUMN hod_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL")
        if "semester_start_date" not in class_columns:
            conn.execute("ALTER TABLE classes ADD COLUMN semester_start_date TEXT NOT NULL DEFAULT ''")
        if "process_id" not in session_columns:
            conn.execute("ALTER TABLE attendance_sessions ADD COLUMN process_id INTEGER")
        if "launch_attempts" not in session_columns:
            conn.execute("ALTER TABLE attendance_sessions ADD COLUMN launch_attempts INTEGER NOT NULL DEFAULT 0")
        if "started_by_user_id" not in session_columns:
            conn.execute("ALTER TABLE attendance_sessions ADD COLUMN started_by_user_id INTEGER")
        if "heartbeat_at" not in session_columns:
            conn.execute("ALTER TABLE attendance_sessions ADD COLUMN heartbeat_at TEXT")
        if "locked" not in session_columns:
            conn.execute("ALTER TABLE attendance_sessions ADD COLUMN locked INTEGER NOT NULL DEFAULT 0")

        # Add unique index for idempotency (class_id, subject_id, session_date, start_time)
        try:
            conn.execute("""CREATE UNIQUE INDEX IF NOT EXISTS idx_attendance_sessions_idempotent
                ON attendance_sessions(class_id, subject_id, session_date, start_time)""")
        except sqlite3.Error:
            pass  # index may already exist or conflict with existing data
        # Existing installations are assigned a neutral profile; first-time setup names the college.
        has_profile = conn.execute("SELECT 1 FROM institution_profile WHERE id=1").fetchone()
        has_user = conn.execute("SELECT 1 FROM users LIMIT 1").fetchone()
        if not has_profile and has_user:
            conn.execute("INSERT INTO institution_profile(id,name,code,created_at) VALUES(1,?,?,?)",
                         ("Local College", "", datetime.now().isoformat(timespec="seconds")))
        # Seed common engineering departments once; the HOD can add others.
        department_count = conn.execute("SELECT COUNT(*) FROM departments").fetchone()[0]
        if department_count == 0:
            now = datetime.now().isoformat(timespec="seconds")
            defaults = [
                ("CSE", "Computer Science and Engineering", ""),
                ("CIVIL", "Civil Engineering", ""),
                ("AIML", "Artificial Intelligence and Machine Learning", ""),
                ("MECH", "Mechanical Engineering", ""),
                ("ECE", "Electronics and Communication Engineering", ""),
                ("EEE", "Electrical and Electronics Engineering", ""),
                ("ISE", "Information Science and Engineering", ""),
                ("OTHER", "Other Department", "Add a department not listed here"),
            ]
            conn.executemany("INSERT INTO departments(code,name,description,created_at) VALUES(?,?,?,?)",
                             [(code, name, desc, now) for code, name, desc in defaults])
        # Preserve any departments already present in classes created before this update.
        for row in conn.execute("SELECT DISTINCT department FROM classes"):
            code = (row[0] or "").strip().upper()
            if code and not conn.execute("SELECT 1 FROM departments WHERE code=?", (code,)).fetchone():
                now = datetime.now().isoformat(timespec="seconds")
                conn.execute("INSERT INTO departments(code,name,description,created_at) VALUES(?,?,?,?)",
                             (code, code, "Migrated from an existing class", now))


def login_required(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login", next=request.path))
        with db() as conn:
            user = conn.execute("SELECT id, username, role, display_name, is_active FROM users WHERE id=?",
                                (session["user_id"],)).fetchone()
        if not user or not user["is_active"]:
            session.clear()
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapped


@app.context_processor
def institution_context():
    """Make the single-college profile available to every template in this deployment."""
    try:
        with db() as conn:
            profile = conn.execute("SELECT name,code FROM institution_profile WHERE id=1").fetchone()
        return {"institution_name": profile["name"] if profile else "College not configured"}
    except sqlite3.Error:
        return {"institution_name": "College not configured"}


def role_required(*roles):
    def decorator(fn):
        @wraps(fn)
        @login_required
        def wrapped(*args, **kwargs):
            if session.get("role") not in roles:
                return render_template("forbidden.html"), 403
            return fn(*args, **kwargs)
        return wrapped
    return decorator


def get_hod_department():
    """Get the department code assigned to the current HOD user."""
    if session.get("role") != "hod":
        return None
    with db() as conn:
        user = conn.execute("SELECT department FROM users WHERE id=?", (session["user_id"],)).fetchone()
    return user["department"] if user and user["department"] else None


def hod_department_required(fn):
    """Decorator to enforce HOD department isolation.

    For HOD users, ensures they can only access their assigned department.
    For non-HOD users (principal, lecturer), allows access without department filtering.
    """
    @wraps(fn)
    @role_required("hod")
    def wrapped(*args, **kwargs):
        hod_dept = get_hod_department()
        if not hod_dept:
            flash("No department assigned to your account. Contact the Principal.", "error")
            return redirect(url_for("index"))
        # Pass the department to the route function
        return fn(*args, hod_department=hod_dept, **kwargs)
    return wrapped


def audit(action, target_type="", target_id="", details=""):
    """Write a small audit event without allowing logging failures to break a request or scheduler thread."""
    try:
        try:
            actor_id = session.get("user_id")
        except RuntimeError:  # background scheduler has no Flask request context
            actor_id = None
        with db() as conn:
            conn.execute(
                "INSERT INTO audit_logs(actor_user_id,action,target_type,target_id,details,created_at) VALUES(?,?,?,?,?,?)",
                (actor_id, action, target_type, str(target_id), details[:1000], datetime.now().isoformat(timespec="seconds")),
            )
    except Exception:
        pass


def log_access(action, user_id=None, ip=None, user_agent=None):
    """Log access events for security monitoring."""
    try:
        with db() as conn:
            conn.execute(
                "INSERT INTO access_logs(user_id,action,ip,user_agent,created_at) VALUES(?,?,?,?,?)",
                (user_id or session.get("user_id"), action, ip or request.remote_addr, user_agent or request.headers.get("User-Agent"), datetime.now().isoformat(timespec="seconds")),
            )
    except Exception:
        pass


def get_setting(key, default=None):
    """Get a system setting value."""
    try:
        with db() as conn:
            row = conn.execute("SELECT value FROM system_settings WHERE key=?", (key,)).fetchone()
            return row["value"] if row else default
    except sqlite3.Error:
        return default


def set_setting(key, value, description=""):
    """Set a system setting value."""
    try:
        with db() as conn:
            conn.execute("""INSERT INTO system_settings(key,value,updated_at,description) VALUES(?,?,?,?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at, description=excluded.description""",
                (key, value, datetime.now().isoformat(timespec="seconds"), description))
    except sqlite3.Error:
        pass


def class_access_allowed(class_id):
    if session.get("role") == "principal":
        return True
    if session.get("role") == "hod":
        # HODs can only access classes in their assigned department
        hod_dept = get_hod_department()
        if not hod_dept:
            return False
        with db() as conn:
            class_dept = conn.execute(
                "SELECT department FROM classes WHERE id=?", (class_id,)
            ).fetchone()
            department = conn.execute(
                "SELECT code,name FROM departments WHERE upper(trim(code))=upper(trim(?)) "
                "OR upper(trim(name))=upper(trim(?)) LIMIT 1",
                (hod_dept, hod_dept),
            ).fetchone()
        if not class_dept:
            return False
        allowed_departments = {hod_dept.strip().casefold()}
        if department:
            allowed_departments.update({department["code"].strip().casefold(), department["name"].strip().casefold()})
        return class_dept["department"].strip().casefold() in allowed_departments
    if session.get("role") != "lecturer":
        return False
    with db() as conn:
        return bool(conn.execute(
            "SELECT 1 FROM lecturer_assignments WHERE user_id=? AND class_id=? LIMIT 1",
            (session.get("user_id"), class_id),
        ).fetchone())


def class_access_required(fn):
    @wraps(fn)
    @login_required
    def wrapped(*args, **kwargs):
        class_id = kwargs.get("class_id")
        if class_id is None or not class_access_allowed(class_id):
            return render_template("forbidden.html"), 403
        return fn(*args, **kwargs)
    return wrapped


def lecturer_subject_scope(class_id):
    """Return assigned subject IDs, or None when the user may access the whole class."""
    if session.get("role") != "lecturer":
        return None
    with db() as conn:
        class_wide = conn.execute(
            "SELECT 1 FROM lecturer_assignments WHERE user_id=? AND class_id=? AND subject_id IS NULL LIMIT 1",
            (session.get("user_id"), class_id),
        ).fetchone()
        if class_wide:
            return None
        return {row[0] for row in conn.execute(
            "SELECT subject_id FROM lecturer_assignments WHERE user_id=? AND class_id=? AND subject_id IS NOT NULL",
            (session.get("user_id"), class_id),
        )}


def subject_scope_clause(column, allowed_subject_ids):
    """Build a safe SQL suffix for a known subject-id column."""
    if allowed_subject_ids is None:
        return "", []
    if not allowed_subject_ids:
        return " AND 1=0", []
    ids = sorted(allowed_subject_ids)
    placeholders = ",".join("?" for _ in ids)
    return f" AND {column} IN ({placeholders})", ids


def attendance_date_filter(column="a.session_date"):
    """Build a validated optional date range for attendance list queries."""
    start_date = request.args.get("start_date", "").strip()
    end_date = request.args.get("end_date", "").strip()
    try:
        if start_date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", start_date):
            date.fromisoformat(start_date)
        elif start_date:
            raise ValueError
        if end_date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", end_date):
            date.fromisoformat(end_date)
        elif end_date:
            raise ValueError
    except ValueError:
        abort(400, description="Dates must use the YYYY-MM-DD format.")
    if start_date and end_date and start_date > end_date:
        abort(400, description="The start date must be on or before the end date.")

    clauses, params = [], []
    if start_date:
        clauses.append(f" AND {column} >= ?")
        params.append(start_date)
    if end_date:
        clauses.append(f" AND {column} <= ?")
        params.append(end_date)
    return "".join(clauses), params, start_date, end_date


def _date_range_label(start_date, end_date):
    if start_date and end_date:
        return f"{start_date} to {end_date}"
    if start_date:
        return f"From {start_date} onward"
    if end_date:
        return f"Through {end_date}"
    return "All dates"


def _date_range_filename(start_date, end_date):
    if not start_date and not end_date:
        return "_all_dates"
    if start_date and end_date:
        return f"_{start_date}_to_{end_date}"
    if start_date:
        return f"_from_{start_date}"
    return f"_through_{end_date}"


def load_students():
    """Face-enrolled students are read-only here to protect the recognition file."""
    students = {}
    if FEATURES_FILE.exists():
        try:
            data = json.loads(FEATURES_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for roll, record in data.items():
                    if isinstance(record, dict):
                        students[str(roll)] = {
                            "roll": str(roll),
                            "name": str(record.get("name") or record.get("full_name") or record.get("student_name") or "Unknown"),
                            "enrolled": True,
                        }
        except (OSError, json.JSONDecodeError):
            pass
        
    try:
        with db() as conn:
            for row in conn.execute("SELECT roll, display_name FROM student_overrides"):
                if row["roll"] in students:
                    students[row["roll"]]["name"] = row["display_name"]
            for row in conn.execute("SELECT roll, full_name FROM pending_students"):
                if row["roll"] not in students:
                    students[row["roll"]] = {"roll": row["roll"], "name": row["full_name"], "enrolled": False}
    except sqlite3.Error:
        pass
    return students


def registered_student_rolls_for_department(department):
    """Return active student rolls registered in the selected engineering branch."""
    if not LEGACY_ATTENDANCE_DB.exists():
        return set()
    legacy = None
    try:
        branch_names = {str(department).strip()}
        with db() as conn:
            branch = conn.execute("SELECT code,name FROM departments WHERE upper(trim(code))=upper(trim(?)) OR upper(trim(name))=upper(trim(?)) LIMIT 1",
                                  (department, department)).fetchone()
        if branch:
            branch_names.update((branch["code"].strip(), branch["name"].strip()))
        legacy = sqlite3.connect(LEGACY_ATTENDANCE_DB, timeout=3)
        placeholders = ",".join("?" for _ in branch_names)
        rows = legacy.execute(f"""SELECT DISTINCT st.roll_number
            FROM students st
            JOIN sections sec ON sec.id=st.section_id
            JOIN academic_levels al ON al.id=sec.academic_level_id
            JOIN courses co ON co.id=al.course_id
            WHERE st.is_active=1 AND upper(trim(co.name)) IN ({placeholders})""",
            tuple(value.upper() for value in branch_names)).fetchall()
        return {str(row[0]) for row in rows}
    except sqlite3.Error:
        return set()
    finally:
        if legacy is not None:
            legacy.close()


def attendance_file(day_text):
    try:
        datetime.strptime(day_text, "%Y-%m-%d")
    except (TypeError, ValueError):
        day_text = date.today().isoformat()
    return ATTENDANCE_DIR / f"attendance_{day_text}.csv"


def load_attendance(day_text):
    """Merge daily CSV rows and both desktop/web class-session databases."""
    records = {}
    path = attendance_file(day_text)
    if path.exists():
        try:
            with path.open("r", newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    roll = (row.get("Roll Number") or row.get("roll_number") or row.get("Roll") or row.get("roll") or "").strip()
                    if not roll:
                        continue
                    records[roll] = {
                        "roll": roll,
                        "name": (row.get("Name") or row.get("Student Name") or row.get("full_name") or "").strip(),
                        "time": (row.get("Time") or row.get("Timestamp") or row.get("time") or "").strip(),
                        "status": (row.get("Status") or row.get("status") or "Present").strip() or "Present",
                        "class_name": (row.get("Class") or row.get("Section") or row.get("class_name") or "").strip(),
                    }
        except OSError:
            pass
    if LEGACY_ATTENDANCE_DB.exists():
        legacy = None
        try:
            legacy = sqlite3.connect(LEGACY_ATTENDANCE_DB, timeout=3)
            legacy.row_factory = sqlite3.Row
            legacy_rows = legacy.execute("""SELECT st.roll_number AS roll,st.full_name AS student_name,
                sec.name AS class_name,r.status,r.marked_at FROM attendance_records r
                JOIN attendance_sessions a ON a.id=r.session_id
                JOIN students st ON st.id=r.student_id
                JOIN sections sec ON sec.id=a.section_id
                WHERE a.session_date=? ORDER BY r.marked_at""", (day_text,)).fetchall()
            for row in legacy_rows:
                records[row["roll"]] = {"roll": row["roll"], "name": row["student_name"],
                                         "time": row["marked_at"], "status": row["status"],
                                         "class_name": row["class_name"]}
        except sqlite3.Error:
            pass
        finally:
            if legacy is not None:
                legacy.close()
    try:
        with db() as conn:
            rows = conn.execute("""SELECT r.roll,r.student_name,r.status,r.marked_at,c.class_code AS class_name
                FROM attendance_records r JOIN attendance_sessions a ON a.id=r.session_id
                JOIN classes c ON c.id=a.class_id
                WHERE a.session_date=? ORDER BY r.marked_at""", (day_text,)).fetchall()
        for row in rows:
            records[row["roll"]] = {"roll": row["roll"], "name": row["student_name"],
                                    "time": row["marked_at"], "status": row["status"],
                                    "class_name": row["class_name"]}
    except sqlite3.Error:
        # Keep the dashboard usable if opened against an older database before migrations run.
        pass
    return records


def student_class_labels():
    """Return class labels for students so unmarked dashboard rows remain contextualized."""
    labels = defaultdict(set)
    try:
        with db() as conn:
            rows = conn.execute("""SELECT cs.roll,c.class_code FROM class_students cs
                JOIN classes c ON c.id=cs.class_id""").fetchall()
        for row in rows:
            labels[row["roll"]].add(row["class_code"])
    except sqlite3.Error:
        pass
    if LEGACY_ATTENDANCE_DB.exists():
        legacy = None
        try:
            legacy = sqlite3.connect(LEGACY_ATTENDANCE_DB, timeout=3)
            for roll, class_name in legacy.execute("""SELECT st.roll_number,sec.name
                FROM students st JOIN sections sec ON sec.id=st.section_id"""):
                if class_name:
                    labels[str(roll)].add(str(class_name))
        except sqlite3.Error:
            pass
        finally:
            if legacy is not None:
                legacy.close()
    return {roll: ", ".join(sorted(names, key=str.casefold)) for roll, names in labels.items()}


def class_attendance_summaries(day_text):
    """Build a class/session roster summary with named present, absent, and excused students."""
    students = load_students()
    summaries = []

    try:
        with db() as conn:
            sessions = conn.execute("""SELECT a.id,a.class_id,a.subject_id,a.session_date,a.start_time,a.end_time,
                a.status,c.class_code,c.department,s.code AS subject_code,s.name AS subject_name
                FROM attendance_sessions a JOIN classes c ON c.id=a.class_id
                JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id WHERE a.session_date=?
                ORDER BY c.class_code,a.start_time,s.code""", (day_text,)).fetchall()
            for session_row in sessions:
                roster = conn.execute("SELECT roll FROM class_students WHERE class_id=? ORDER BY roll",
                                      (session_row["class_id"],)).fetchall()
                marks = {r["roll"]: r["status"] for r in conn.execute(
                    "SELECT roll,status FROM attendance_records WHERE session_id=?", (session_row["id"],)
                ).fetchall()}
                present, absent, excused, unmarked = [], [], [], []
                for item in roster:
                    roll = item["roll"]
                    name = students.get(roll, {}).get("name", roll)
                    label = f"{name} ({roll})"
                    recorded_status = marks.get(roll)
                    if recorded_status is None and session_row["status"] != "completed":
                        unmarked.append(label)
                        continue
                    status = (recorded_status or "Absent").casefold()
                    if status in {"present", "late"}:
                        present.append(label)
                    elif status == "excused":
                        excused.append(label)
                    else:
                        absent.append(label)
                summaries.append({"session_key": f"workspace:{session_row['id']}",
                    "session_id": session_row["id"], "class_id": session_row["class_id"],
                    "class_name": session_row["class_code"], "department": session_row["department"],
                    "subject": f"{session_row['subject_code']} — {session_row['subject_name']}",
                    "time": f"{session_row['start_time']}–{session_row['end_time']}",
                    "status": session_row["status"], "present": present, "absent": absent,
                    "excused": excused, "unmarked": unmarked, "roster_count": len(roster), "source": "Class workspace"})
    except sqlite3.Error:
        pass

    if LEGACY_ATTENDANCE_DB.exists():
        legacy = None
        try:
            legacy = sqlite3.connect(LEGACY_ATTENDANCE_DB, timeout=3)
            legacy.row_factory = sqlite3.Row
            sessions = legacy.execute("""SELECT a.id,a.section_id,a.subject,a.start_time,a.end_time,a.status,
                sec.name AS class_name,co.name AS department FROM attendance_sessions a
                JOIN sections sec ON sec.id=a.section_id
                JOIN academic_levels al ON al.id=sec.academic_level_id
                JOIN courses co ON co.id=al.course_id WHERE a.session_date=?
                ORDER BY sec.name,a.start_time,a.subject""", (day_text,)).fetchall()
            for session_row in sessions:
                roster = legacy.execute("SELECT roll_number,full_name FROM students WHERE section_id=? AND is_active=1 ORDER BY roll_number",
                                        (session_row["section_id"],)).fetchall()
                # Resolve recorded student IDs back to roll numbers for display.
                student_ids = {r["roll_number"]: r["full_name"] for r in roster}
                marked_rolls = {r["roll_number"] for r in legacy.execute(
                    "SELECT st.roll_number FROM attendance_records ar JOIN students st ON st.id=ar.student_id "
                    "WHERE ar.session_id=? AND lower(ar.status) IN ('present','late')",
                    (session_row["id"],)).fetchall()}
                present, absent, unmarked = [], [], []
                for roll, name in student_ids.items():
                    label = f"{name} ({roll})"
                    if roll in marked_rolls:
                        present.append(label)
                    elif session_row["status"] == "completed":
                        absent.append(label)
                    else:
                        unmarked.append(label)
                summaries.append({"session_key": f"desktop:{session_row['id']}",
                    "class_name": session_row["class_name"], "department": session_row["department"],
                    "subject": session_row["subject"], "time": f"{session_row['start_time']}–{session_row['end_time']}",
                    "status": session_row["status"], "present": present, "absent": absent,
                    "excused": [], "unmarked": unmarked, "roster_count": len(roster), "source": "Desktop session"})
        except sqlite3.Error:
            pass
        finally:
            if legacy is not None:
                legacy.close()
    return summaries


def all_days():
    days = []
    for p in ATTENDANCE_DIR.glob("attendance_*.csv"):
        day_text = p.stem.replace("attendance_", "", 1)
        try:
            datetime.strptime(day_text, "%Y-%m-%d")
            days.append(day_text)
        except ValueError:
            continue
    try:
        with db() as conn:
            days.extend(row[0] for row in conn.execute("SELECT DISTINCT session_date FROM attendance_sessions"))
    except sqlite3.Error:
        pass
    if LEGACY_ATTENDANCE_DB.exists():
        legacy = None
        try:
            legacy = sqlite3.connect(LEGACY_ATTENDANCE_DB, timeout=3)
            days.extend(row[0] for row in legacy.execute("SELECT DISTINCT session_date FROM attendance_sessions"))
        except sqlite3.Error:
            pass
        finally:
            if legacy is not None:
                legacy.close()
    return sorted(set(days))


def dashboard_data(day_text, search="", classes_by_roll=None, branch="all", class_id=""):
    students = load_students()
    if classes_by_roll is None:
        classes_by_roll = student_class_labels()
    attendance = load_attendance(day_text)
    memberships_by_roll = defaultdict(list)
    try:
        with db() as conn:
            memberships = conn.execute("""SELECT cs.roll,c.id AS class_id,c.class_code,c.department
                FROM class_students cs JOIN classes c ON c.id=cs.class_id""").fetchall()
        for membership in memberships:
            memberships_by_roll[membership["roll"]].append({
                "id": str(membership["class_id"]), "department": str(membership["department"]),
                "class_code": str(membership["class_code"]),
            })
    except sqlite3.Error:
        pass
    complete = []
    for roll, student in students.items():
        rec = attendance.get(roll)
        complete.append({
            "roll": roll, "name": (rec.get("name") if rec and rec.get("name") else student["name"]),
            "time": rec["time"] if rec else "—",
            "status": rec["status"] if rec else ("Pending enrollment" if not student["enrolled"] else "Absent"),
            "class_name": (rec.get("class_name") if rec else "") or classes_by_roll.get(roll, "—"),
            "memberships": memberships_by_roll.get(roll, []),
            "enrolled": student["enrolled"],
        })
    for roll, rec in attendance.items():
        if roll not in students:
            complete.append({"roll": roll, "name": rec["name"] or "Unknown student", "time": rec["time"] or "—",
                             "status": rec["status"], "class_name": rec.get("class_name") or classes_by_roll.get(roll, "—"),
                             "memberships": memberships_by_roll.get(roll, []),
                             "enrolled": True})
    complete.sort(key=lambda r: (r["status"].lower() != "present", r["name"].lower(), r["roll"]))
    rows = complete
    if search:
        n = search.casefold()
        rows = [r for r in complete if n in r["roll"].casefold() or n in r["name"].casefold()]
    if branch != "all":
        rows = [r for r in rows if any(m["department"].casefold() == branch.casefold() for m in r["memberships"])]
    if class_id:
        rows = [r for r in rows if any(m["id"] == str(class_id) for m in r["memberships"])]
    enrolled = [s for s in students.values() if s["enrolled"]]
    present = sum(1 for r in complete if r["status"].casefold() in {"present", "late"})
    total = len(enrolled)
    enrolled_present = sum(1 for r in complete if r["enrolled"] and r["status"].casefold() in {"present", "late"})
    return {"rows": rows, "all_rows": complete, "total": total, "present": enrolled_present,
            "absent": max(total - enrolled_present, 0),
            "rate": round(enrolled_present / total * 100) if total else 0,
            "pending": sum(1 for s in students.values() if not s["enrolled"]),
            "attendance_count": len(attendance), "all_days": all_days()}


def student_attendance_stats(roll):
    """Build a semester-to-date report from class sessions, legacy sessions, and CSVs."""
    events = []
    configured_starts = []
    web_class_ids = set()

    with db() as conn:
        memberships = conn.execute("""SELECT c.id,c.semester_start_date
            FROM class_students cs JOIN classes c ON c.id=cs.class_id WHERE cs.roll=?""", (roll,)).fetchall()
        web_class_ids = {row["id"] for row in memberships}
        configured_starts.extend(row["semester_start_date"] for row in memberships
                                 if row["semester_start_date"])
        if web_class_ids:
            placeholders = ",".join("?" for _ in web_class_ids)
            rows = conn.execute(f"""SELECT a.id,a.session_date,a.start_time,a.status AS session_status,
                    c.class_code,s.code AS subject,r.status AS record_status,r.marked_at
                FROM attendance_sessions a
                JOIN classes c ON c.id=a.class_id
                JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id
                LEFT JOIN attendance_records r ON r.session_id=a.id AND r.roll=?
                WHERE a.class_id IN ({placeholders}) AND a.status='completed'
                ORDER BY a.session_date,a.start_time""", (roll, *web_class_ids)).fetchall()
            for row in rows:
                marked_at = row["marked_at"] or ""
                events.append({"date": row["session_date"],
                    "time": marked_at.split("T")[-1][:8] if "T" in marked_at else (marked_at[-8:] or row["start_time"]),
                    "class_name": row["class_code"], "subject": row["subject"],
                    "status": row["record_status"] or "Absent", "source": "class"})

    if LEGACY_ATTENDANCE_DB.exists():
        legacy = None
        try:
            legacy = sqlite3.connect(LEGACY_ATTENDANCE_DB, timeout=3)
            legacy.row_factory = sqlite3.Row
            rows = legacy.execute("""SELECT a.session_date,a.start_time,a.status AS session_status,
                    sec.name AS class_name,a.subject,r.status AS record_status,r.marked_at
                FROM attendance_sessions a
                JOIN sections sec ON sec.id=a.section_id
                JOIN students st ON st.section_id=a.section_id AND st.roll_number=?
                LEFT JOIN attendance_records r ON r.session_id=a.id AND r.student_id=st.id
                WHERE a.status='completed' ORDER BY a.session_date,a.start_time""", (roll,)).fetchall()
            for row in rows:
                marked_at = row["marked_at"] or ""
                events.append({"date": row["session_date"],
                    "time": marked_at.split(" ")[-1][:8] if marked_at else row["start_time"],
                    "class_name": row["class_name"], "subject": row["subject"],
                    "status": row["record_status"] or "Absent", "source": "legacy"})
        except sqlite3.Error:
            pass
        finally:
            if legacy is not None:
                legacy.close()

    # CSV workflows do not always have a matching session row. Read both the
    # current data folder and the old project-root folder for backward compatibility.
    csv_dirs = {ATTENDANCE_DIR, BASE_DIR / "attendance_records"}
    for csv_dir in csv_dirs:
        for path in csv_dir.glob("attendance_*.csv"):
            day_text = path.stem.removeprefix("attendance_")
            try:
                date.fromisoformat(day_text)
                with path.open("r", newline="", encoding="utf-8-sig") as stream:
                    for row in csv.DictReader(stream):
                        row_roll = (row.get("Roll Number") or row.get("roll_number") or
                                    row.get("Roll") or row.get("roll") or "").strip()
                        if row_roll != roll:
                            continue
                        events.append({"date": day_text,
                            "time": (row.get("Time") or row.get("Timestamp") or row.get("time") or "").strip(),
                            "class_name": (row.get("Class") or row.get("Section") or row.get("class_name") or "").strip(),
                            "subject": (row.get("Subject") or row.get("subject") or "").strip(),
                            "status": (row.get("Status") or row.get("status") or "Present").strip() or "Present",
                            "source": "csv"})
            except (OSError, ValueError):
                continue

    all_event_dates = [event["date"] for event in events if event.get("date")]
    valid_starts = []
    for value in configured_starts:
        try:
            valid_starts.append(date.fromisoformat(value))
        except (TypeError, ValueError):
            continue
    # Older classes have no configured date yet; use their first recorded session
    # until the HOD sets the actual semester start date in class settings.
    period_start = min(valid_starts).isoformat() if valid_starts else (min(all_event_dates) if all_event_dates else "")
    if period_start:
        events = [event for event in events if event["date"] >= period_start]
    events.sort(key=lambda event: (event["date"], event["time"], event["class_name"], event["subject"]))

    present_statuses = {"present", "late"}
    countable_events = [event for event in events if event["status"].casefold() != "excused"]
    present_events = [event for event in countable_events if event["status"].casefold() in present_statuses]
    tracked_sessions = len(countable_events)
    present_sessions = len(present_events)
    present_days = len({event["date"] for event in present_events})
    rate = round(present_sessions / tracked_sessions * 100) if tracked_sessions else 0
    return {"present_days": present_days, "present_sessions": present_sessions,
            "tracked_sessions": tracked_sessions, "rate": rate,
            "period_start": period_start, "start_is_configured": bool(valid_starts),
            "records": events}


@app.route("/setup", methods=["GET", "POST"])
def setup():
    with db() as conn:
        count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if count:
        return redirect(url_for("login"))
    error = None
    if request.method == "POST":
        institution_name = request.form.get("institution_name", "").strip()
        institution_code = request.form.get("institution_code", "").strip().upper()
        username = request.form.get("username", "").strip()
        display_name = request.form.get("display_name", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")
        if not institution_name or not username or not display_name:
            error = "Enter the college name, your name, and a username."
        elif len(institution_name) > 160 or len(institution_code) > 32 or len(username) > 80 or len(display_name) > 120:
            error = "One or more fields are too long."
        elif not password_meets_policy(password):
            error = "Password must be at least 6 characters and include uppercase and lowercase letters, a number, and a special character."
        elif password != confirm:
            error = "Passwords do not match."
        else:
            with db() as conn:
                conn.execute("""INSERT INTO institution_profile(id,name,code,created_at) VALUES(1,?,?,?)
                    ON CONFLICT(id) DO UPDATE SET name=excluded.name,code=excluded.code""",
                             (institution_name, institution_code, datetime.now().isoformat(timespec="seconds")))
                conn.execute("INSERT INTO users(username,password_hash,role,display_name,created_at) VALUES(?,?,?,?,?)",
                             (username, generate_password_hash(password), "principal", display_name, datetime.now().isoformat(timespec="seconds")))
            flash("Principal account created. Sign in to continue.", "success")
            return redirect(url_for("login"))
    return render_template("setup.html", error=error)


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        if session.get("role") == "principal":
            return redirect(url_for("principal_dashboard"))
        elif session.get("role") == "hod":
            return redirect(url_for("index"))
        else:
            return redirect(url_for("lecturer_dashboard"))
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with db() as conn:
            user = conn.execute("SELECT * FROM users WHERE username=? AND role='principal'", (username,)).fetchone()
        if user and user["is_active"] and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["display_name"] = user["display_name"]
            session["role"] = user["role"]
            if user["role"] == "principal":
                return redirect(url_for("principal_dashboard"))
            elif user["role"] == "hod":
                return redirect(url_for("index"))
            else:
                return redirect(url_for("lecturer_dashboard"))
        error = "Invalid username or password, or account disabled."
    with db() as conn:
        has_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] > 0
    return render_template("login.html", error=error, has_users=has_users)


@app.route("/hod-login", methods=["GET", "POST"])
def hod_login():
    """Separate login page for HOD accounts."""
    if session.get("user_id"):
        if session.get("role") == "hod":
            return redirect(url_for("index"))
        elif session.get("role") == "principal":
            return redirect(url_for("principal_dashboard"))
        else:
            return redirect(url_for("lecturer_dashboard"))
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with db() as conn:
            user = conn.execute("SELECT * FROM users WHERE username=? AND role='hod'", (username,)).fetchone()
        if user and user["is_active"] and check_password_hash(user["password_hash"], password):
            if not user["department"]:
                error = "This HOD account has no department assigned. Contact the Principal."
            else:
                with db() as conn:
                    dept = conn.execute("SELECT id FROM departments WHERE upper(trim(code))=upper(trim(?)) OR upper(trim(name))=upper(trim(?)) LIMIT 1",
                                        (user["department"], user["department"])).fetchone()
                if not dept:
                    error = "The department assigned to this HOD account is unavailable. Contact the Principal."
                else:
                    session.clear()
                    session["user_id"] = user["id"]
                    session["username"] = user["username"]
                    session["display_name"] = user["display_name"]
                    session["role"] = user["role"]
                    return redirect(url_for("department_dashboard", department_id=dept["id"]))
        else:
            error = "Invalid HOD username or password, or account disabled."
    return render_template("hod_login.html", error=error)


@app.route("/lecturer-login", methods=["GET", "POST"])
def lecturer_login():
    """Separate login page for Lecturer accounts."""
    if session.get("user_id"):
        if session.get("role") == "lecturer":
            return redirect(url_for("lecturer_dashboard"))
        elif session.get("role") == "principal":
            return redirect(url_for("principal_dashboard"))
        else:
            return redirect(url_for("index"))
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with db() as conn:
            user = conn.execute("SELECT * FROM users WHERE username=? AND role='lecturer'", (username,)).fetchone()
        if user and user["is_active"] and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["display_name"] = user["display_name"]
            session["role"] = user["role"]
            return redirect(url_for("lecturer_dashboard"))
        error = "Invalid Lecturer username or password, or account disabled."
    return render_template("lecturer_login.html", error=error)


@app.route("/reset-password", methods=["GET", "POST"])
def reset_password():
    """Password reset for all roles: Principal (self), HOD (self + others), Lecturer (requests HOD verification)."""
    error = None
    success = None
    role = request.args.get("role", "").strip()  # principal, hod, or lecturer

    if request.method == "POST":
        target_username = request.form.get("target_username", "").strip()
        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get("confirm_password", "")
        verifying_username = request.form.get("verifying_username", "").strip()
        verifying_password = request.form.get("verifying_password", "")

        # Determine the verifying role from form or URL
        verifying_role = request.form.get("verifying_role", role)

        if not target_username:
            error = "Enter the account username to reset."
        elif not password_meets_policy(new_password):
            error = "New password must be at least 6 characters and include uppercase and lowercase letters, a number, and a special character."
        elif new_password != confirm_password:
            error = "The new passwords do not match."
        else:
            with db() as conn:
                target = conn.execute("SELECT id, username, password_hash, role, is_active FROM users WHERE username=?", (target_username,)).fetchone()

                if not target or not target["is_active"]:
                    error = "That active account could not be found."
                else:
                    # Principal: self-service reset (no higher authority)
                    if target["role"] == "principal" and verifying_role == "principal":
                        if target_username != verifying_username:
                            error = "Principal can only reset their own password."
                        elif not check_password_hash(target["password_hash"], verifying_password):
                            error = "Current password is incorrect."
                        else:
                            conn.execute("UPDATE users SET password_hash=? WHERE id=?",
                                         (generate_password_hash(new_password), target["id"]))
                            audit("password_reset", "user", target["username"], "Self-service reset by Principal")
                            success = "Password reset successfully. Sign in with the new password."

                    # HOD: can reset any user's password with their HOD credentials
                    elif verifying_role == "hod":
                        if not verifying_username or not verifying_password:
                            error = "Enter your HOD username and current password to verify."
                        else:
                            hod = conn.execute("SELECT * FROM users WHERE username=? AND role='hod'", (verifying_username,)).fetchone()
                            if not hod or not hod["is_active"] or not check_password_hash(hod["password_hash"], verifying_password):
                                error = "HOD verification failed. Check the HOD username and current password."
                            else:
                                conn.execute("UPDATE users SET password_hash=? WHERE id=?",
                                             (generate_password_hash(new_password), target["id"]))
                                audit("password_reset", "user", target["username"], f"Verified by HOD {hod['username']}")
                                success = "Password reset successfully. Sign in with the new password."

                    # Lecturer: requests reset, requires HOD verification
                    elif target["role"] == "lecturer" and verifying_role == "lecturer":
                        if not verifying_username or not verifying_password:
                            error = "Enter the HOD's username and password to authorize this reset."
                        else:
                            hod = conn.execute("SELECT * FROM users WHERE username=? AND role='hod'", (verifying_username,)).fetchone()
                            if not hod or not hod["is_active"] or not check_password_hash(hod["password_hash"], verifying_password):
                                error = "HOD verification failed. Check the HOD username and current password."
                            else:
                                conn.execute("UPDATE users SET password_hash=? WHERE id=?",
                                             (generate_password_hash(new_password), target["id"]))
                                audit("password_reset", "user", target["username"], f"Lecturer reset verified by HOD {hod['username']}")
                                success = "Password reset successfully. Sign in with the new password."
                    else:
                        error = "Invalid reset request for this role."

            if success:
                flash(success, "success")
                # Redirect to appropriate login page based on target role
                if target["role"] == "principal":
                    return redirect(url_for("login"))
                elif target["role"] == "hod":
                    return redirect(url_for("hod_login"))
                else:
                    return redirect(url_for("lecturer_login"))

    return render_template("reset_password.html", error=error, role=role)


@app.post("/logout")
@login_required
def logout():
    role = session.get("role")
    session.clear()
    login_endpoint = {"hod": "hod_login", "lecturer": "lecturer_login"}.get(role, "login")
    return redirect(url_for(login_endpoint))


@app.route("/principal")
@role_required("principal")
def principal_dashboard():
    """Principal dashboard showing global statistics across all departments."""
    today = date.today().isoformat()

    with db() as conn:
        # Get all departments with their stats
        departments = conn.execute("""
            SELECT d.*,
                (SELECT COUNT(*) FROM classes c
                 WHERE upper(c.department)=upper(d.code) OR upper(c.department)=upper(d.name)) as class_count,
                u.display_name as hod_name
            FROM departments d
            LEFT JOIN users u ON u.id = d.hod_user_id
            ORDER BY d.name COLLATE NOCASE
        """).fetchall()

        # Calculate stats for each department
        dept_stats = []
        total_students = 0
        total_present_today = 0
        total_absent_today = 0

        for dept in departments:
            # Count students in this department
            student_count = conn.execute("""
                SELECT COUNT(DISTINCT cs.roll)
                FROM class_students cs
                JOIN classes c ON c.id = cs.class_id
                WHERE upper(c.department)=upper(?) OR upper(c.department)=upper(?)
            """, (dept["code"], dept["name"])).fetchone()[0] or 0

            # Get present/absent for today
            present_count = 0
            absent_count = 0

            # Get sessions for today in this department
            sessions = conn.execute("""
                SELECT a.id FROM attendance_sessions a
                JOIN classes c ON c.id = a.class_id
                WHERE a.session_date = ? AND a.status = 'completed'
                AND (upper(c.department)=upper(?) OR upper(c.department)=upper(?))
            """, (today, dept["code"], dept["name"])).fetchall()

            if sessions:
                session_ids = [s["id"] for s in sessions]
                placeholders = ",".join("?" for _ in session_ids)

                # Present count
                present_rows = conn.execute(f"""
                    SELECT COUNT(DISTINCT ar.roll)
                    FROM attendance_records ar
                    JOIN class_students cs ON cs.roll = ar.roll
                    JOIN classes c ON c.id = cs.class_id
                    WHERE ar.session_id IN ({placeholders})
                    AND ar.status IN ('Present', 'Late')
                    AND (upper(c.department)=upper(?) OR upper(c.department)=upper(?))
                """, (*session_ids, dept["code"], dept["name"])).fetchone()
                present_count = present_rows[0] if present_rows else 0

                # Total students in those sessions
                total_in_sessions = conn.execute(f"""
                    SELECT COUNT(DISTINCT cs.roll)
                    FROM class_students cs
                    JOIN classes c ON c.id = cs.class_id
                    WHERE cs.class_id IN (
                        SELECT DISTINCT class_id FROM attendance_sessions WHERE id IN ({placeholders})
                    )
                    AND (upper(c.department)=upper(?) OR upper(c.department)=upper(?))
                """, (*session_ids, dept["code"], dept["name"])).fetchone()
                total_in_sessions = total_in_sessions[0] if total_in_sessions else 0
                absent_count = max(total_in_sessions - present_count, 0)

            dept_stats.append({
                "id": dept["id"],
                "code": dept["code"],
                "name": dept["name"],
                "hod_user_id": dept["hod_user_id"],
                "hod_name": dept["hod_name"],
                "student_count": student_count,
                "present_today": present_count,
                "absent_today": absent_count
            })

            total_students += student_count
            total_present_today += present_count
            total_absent_today += absent_count

    import threading
    scheduler_running = any(thread.name == "attendance-scheduler" and thread.is_alive()
                            for thread in threading.enumerate())
    return render_template("principal_dashboard.html",
                           departments=dept_stats,
                           total_students=total_students,
                           total_present_today=total_present_today,
                           total_absent_today=total_absent_today,
                           selected_date=today,
                           scheduler_running=scheduler_running,
                           display_name=session.get("display_name", "Principal"),
                           username=session.get("username", ""))


@app.post("/principal/create-hod")
@role_required("principal")
def create_hod():
    """Create an HOD account and assign to a department."""
    department_code = request.form.get("department_code", "").strip().upper()
    display_name = request.form.get("display_name", "").strip()
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    confirm = request.form.get("confirm_password", "")

    error = None
    if not department_code or not display_name or not username or not password:
        error = "All fields are required."
    elif not password_meets_policy(password):
        error = "Password must be at least 6 characters and include uppercase and lowercase letters, a number, and a special character."
    elif password != confirm:
        error = "Passwords do not match."
    else:
        with db() as conn:
            # Check if department exists
            dept = conn.execute("SELECT * FROM departments WHERE code=?", (department_code,)).fetchone()
            if not dept:
                error = "Department not found."
            elif dept["hod_user_id"]:
                error = "This department already has an HOD assigned."
            else:
                # Check username uniqueness
                existing = conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone()
                if existing:
                    error = "Username already exists."
                else:
                    # Create HOD user
                    cursor = conn.execute("INSERT INTO users(username,password_hash,role,display_name,created_at,department) VALUES(?,?,?,?,?,?)",
                                         (username, generate_password_hash(password), "hod", display_name, datetime.now().isoformat(timespec="seconds"), department_code))
                    hod_user_id = cursor.lastrowid

                    # Update department with HOD
                    conn.execute("UPDATE departments SET hod_user_id=? WHERE code=?", (hod_user_id, department_code))

                    audit("hod_created", "user", username, f"Created by Principal for department {department_code}")
                    flash(f"HOD account created for {department_code}. You can now manage this department's workspace.", "success")
                    return redirect(url_for("principal_department_dashboard", department_id=dept["id"]))

    if error:
        flash(error, "error")
    return redirect(url_for("principal_dashboard"))


@app.route("/lecturer")
@role_required("lecturer")
def lecturer_dashboard():
    with db() as conn:
        assignments = conn.execute("""SELECT c.id AS class_id,c.class_code,c.department,c.semester,c.section,c.academic_year,
            s.name AS subject_name,s.code AS subject_code
            FROM lecturer_assignments la JOIN classes c ON c.id=la.class_id
            LEFT JOIN subjects s ON s.id=la.subject_id AND s.class_id=la.class_id WHERE la.user_id=?
            ORDER BY c.department,c.semester,c.section,s.name""", (session["user_id"],)).fetchall()
    return render_template("lecturer_dashboard.html", display_name=session.get("display_name", "Lecturer"),
                           username=session.get("username", ""), assignments=assignments)


def sync_web_classes_to_desktop_db():
    """Mirror web classes into the legacy Tkinter class tables so registration can choose the matching class."""
    import contextlib
    import io as _io
    with contextlib.redirect_stdout(_io.StringIO()):
        import database as desktop_database
        desktop_database.initialize_database()
        desktop_database.seed_default_categories()
    with db() as web_conn:
        web_classes = web_conn.execute("SELECT id,class_code,department,semester,section,academic_year FROM classes ORDER BY id").fetchall()
    with desktop_database.get_connection() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS web_class_sync (
            web_class_id INTEGER PRIMARY KEY, section_id INTEGER NOT NULL UNIQUE,
            FOREIGN KEY(section_id) REFERENCES sections(id))""")
        active_web_ids = {row["id"] for row in web_classes}
        # Classes can be deleted/recreated in the dashboard. Remove only their stale
        # cross-database mapping; keep the desktop section and any student data intact.
        for old_mapping in conn.execute("SELECT web_class_id FROM web_class_sync").fetchall():
            if old_mapping["web_class_id"] not in active_web_ids:
                conn.execute("DELETE FROM web_class_sync WHERE web_class_id=?",
                             (old_mapping["web_class_id"],))
        category = conn.execute("SELECT id FROM education_categories WHERE name='Engineering'").fetchone()
        if category is None:
            category_id = conn.execute("INSERT INTO education_categories(name) VALUES('Engineering')").lastrowid
        else:
            category_id = category["id"]
        for cls in web_classes:
            course = conn.execute("SELECT id FROM courses WHERE category_id=? AND name=?", (category_id, cls["department"])).fetchone()
            if course is None:
                course_id = conn.execute("INSERT INTO courses(category_id,name) VALUES(?,?)", (category_id, cls["department"])).lastrowid
            else:
                course_id = course["id"]
            level_name = f"B.E. {cls['department']}"
            level = conn.execute("SELECT id FROM academic_levels WHERE course_id=? AND name=?", (course_id, level_name)).fetchone()
            if level is None:
                level_id = conn.execute("INSERT INTO academic_levels(course_id,name,level_order) VALUES(?,?,1)", (course_id, level_name)).lastrowid
            else:
                level_id = level["id"]
            semester_name = f"Semester {cls['semester']}"
            semester = conn.execute("SELECT id FROM semesters WHERE academic_level_id=? AND semester_order=?", (level_id, cls["semester"])).fetchone()
            if semester is None:
                semester_id = conn.execute("INSERT INTO semesters(academic_level_id,name,semester_order) VALUES(?,?,?)", (level_id, semester_name, cls["semester"])).lastrowid
            else:
                semester_id = semester["id"]
                conn.execute("UPDATE semesters SET name=? WHERE id=?", (semester_name, semester_id))
            mapping = conn.execute("SELECT section_id FROM web_class_sync WHERE web_class_id=?", (cls["id"],)).fetchone()
            existing = conn.execute(
                "SELECT id FROM sections WHERE academic_level_id=? AND semester_id=? AND name=?",
                (level_id, semester_id, cls["class_code"]),
            ).fetchone()
            if existing:
                section_id = existing["id"]
            elif mapping:
                section_id = mapping["section_id"]
                conn.execute("UPDATE sections SET academic_level_id=?,semester_id=?,name=? WHERE id=?",
                             (level_id, semester_id, cls["class_code"], section_id))
            else:
                section_id = conn.execute(
                    "INSERT INTO sections(academic_level_id,semester_id,name) VALUES(?,?,?)",
                    (level_id, semester_id, cls["class_code"]),
                ).lastrowid

            owner = conn.execute("SELECT web_class_id FROM web_class_sync WHERE section_id=?", (section_id,)).fetchone()
            if owner and owner["web_class_id"] != cls["id"]:
                raise ValueError(
                    f"Desktop section '{cls['class_code']}' is already linked to another web class. "
                    "Resolve the duplicate class/section mapping before opening Student Manager."
                )
            if mapping and mapping["section_id"] != section_id:
                # A section may have been created manually before its web mapping. Move its
                # enrolled desktop students to the canonical section before repairing the map.
                conn.execute("UPDATE students SET section_id=? WHERE section_id=?",
                             (section_id, mapping["section_id"]))
            conn.execute("""INSERT INTO web_class_sync(web_class_id,section_id) VALUES(?,?)
                ON CONFLICT(web_class_id) DO UPDATE SET section_id=excluded.section_id""",
                (cls["id"], section_id))


def launch_desktop_script(script, *args, startup_wait=1.5, session_id=None):
    """Start a desktop window in its own Windows console and retain startup errors.

    When session_id is supplied the process id is recorded in the attendance
    sessions table immediately after Popen returns, before the startup wait.
    This closes the race where a child that dies during camera initialization
    leaves a "running" session with no PID, which the scheduler then cannot
    detect as stale.
    """
    script = Path(script).resolve()
    if not script.is_file():
        raise FileNotFoundError(f"Desktop program was not found: {script.name}")
    log_dir = DATA_DIR / "launch_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = log_dir / f"{script.stem}_{stamp}.log"
    # Always use this project's environment when available. The dashboard may
    # itself have been started with a system Python that lacks Tk or differs
    # from the OpenCV/MediaPipe versions used by the desktop tools.
    project_python = BASE_DIR / ".venv" / "Scripts" / "python.exe"
    executable = str(project_python) if project_python.is_file() else sys.executable
    creationflags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0) if os.name == "nt" else 0
    with log_path.open("w", encoding="utf-8", errors="replace") as output:
        process = subprocess.Popen(
            [executable, str(script), *map(str, args)],
            cwd=str(BASE_DIR),
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
    if session_id is not None:
        with db() as conn:
            conn.execute("UPDATE attendance_sessions SET process_id=? WHERE id=?",
                         (process.pid, session_id))
    time.sleep(startup_wait)
    if process.poll() is not None:
        if session_id is not None:
            with db() as conn:
                conn.execute("UPDATE attendance_sessions SET process_id=NULL WHERE id=?", (session_id,))
        details = log_path.read_text(encoding="utf-8", errors="replace")[-1800:].strip()
        explanation = details or "The program closed during startup without reporting an error."
        raise RuntimeError(f"{script.name} closed during startup (exit {process.returncode}). {explanation} Log: {log_path}")
    return process.pid, log_path


@app.post("/launch-student-manager")
@role_required("hod")
def launch_student_manager():
    """Launch the existing desktop face-registration UI on the machine running Flask."""
    script = BASE_DIR / "student_manager.py"
    if not script.is_file():
        flash("student_manager.py was not found. Put it in the same project folder as app.py.", "error")
    else:
        try:
            sync_web_classes_to_desktop_db()
            process_id, _log_path = launch_desktop_script(script)
            flash(f"Student Manager opened (process {process_id}). Web classes were synced into its class selector. After registration, refresh this page and assign the student to the class.", "success")
        except Exception as exc:
            flash(f"Could not open student_manager.py or sync class data: {exc}", "error")
    next_path = request.form.get("next", "").strip()
    # Only accept local app paths; never redirect to an external URL.
    if next_path.startswith("/") and not next_path.startswith("//"):
        return redirect(next_path)
    if session.get("role") == "lecturer":
        return redirect(url_for("lecturer_dashboard"))
    if session.get("role") != "hod":
        session.clear()
        return redirect(url_for("login"))
    return redirect(url_for("students_page"))


def _build_lecture_rows(selected_date):
    """Build lecture rows for today's schedule with assigned lecturers and live session status."""
    import datetime
    day_name = datetime.datetime.strptime(selected_date, "%Y-%m-%d").strftime("%A")

    with db() as conn:
        # Get all timetable entries for this day with class, subject, and assigned lecturer info
        entries = conn.execute("""
            SELECT
                t.id AS timetable_id,
                t.day_of_week,
                t.start_time,
                t.end_time,
                t.room,
                c.id AS class_id,
                c.class_code,
                c.department,
                c.semester,
                c.section,
                s.id AS subject_id,
                s.code AS subject_code,
                s.name AS subject_name,
                u.id AS lecturer_id,
                u.display_name AS lecturer_name,
                u.username AS lecturer_username
            FROM timetable_entries t
            JOIN classes c ON c.id = t.class_id
            JOIN subjects s ON s.id = t.subject_id AND s.class_id = t.class_id
            LEFT JOIN lecturer_assignments la ON la.class_id = c.id AND la.subject_id = s.id
            LEFT JOIN users u ON u.id = la.user_id AND u.role = 'lecturer'
            WHERE t.day_of_week = ? AND t.is_active = 1
            ORDER BY t.start_time, c.class_code
        """, (day_name,)).fetchall()

        # Get live sessions for today
        live_sessions = conn.execute("""
            SELECT a.id, a.class_id, a.subject_id, a.session_date, a.start_time, a.end_time, a.status,
                   a.started_at, a.started_by_user_id,
                   u.display_name AS started_by_name,
                   c.class_code, s.code AS subject_code, s.name AS subject_name
            FROM attendance_sessions a
            JOIN classes c ON c.id = a.class_id
            JOIN subjects s ON s.id = a.subject_id AND s.class_id = a.class_id
            LEFT JOIN users u ON u.id = a.started_by_user_id
            WHERE a.session_date = ? AND a.status IN ('running', 'scheduled')
        """, (selected_date,)).fetchall()

    # Build a lookup for live sessions
    live_by_key = {}
    for sess in live_sessions:
        key = (sess["class_id"], sess["subject_id"])
        live_by_key[key] = sess

    # Build a lookup for assigned lecturers from assignments table
    lecturer_by_key = {}
    for entry in entries:
        key = (entry["class_id"], entry["subject_id"])
        if entry["lecturer_id"]:
            lecturer_by_key[key] = {
                "id": entry["lecturer_id"],
                "name": entry["lecturer_name"],
                "username": entry["lecturer_username"]
            }

    # Merge data for template
    lecture_rows = []
    for entry in entries:
        key = (entry["class_id"], entry["subject_id"])
        assigned_lecturer = lecturer_by_key.get(key)
        live_session = live_by_key.get(key)

        # Determine status
        status = "scheduled"
        if live_session:
            status = live_session["status"]  # 'running' or 'scheduled'
        elif assigned_lecturer:
            status = "assigned"
        else:
            status = "unassigned"

        lecture_rows.append({
            "timetable_id": entry["timetable_id"],
            "day": entry["day_of_week"],
            "time": f"{entry['start_time']}–{entry['end_time']}",
            "start_time": entry["start_time"],
            "end_time": entry["end_time"],
            "room": entry["room"],
            "class_id": entry["class_id"],
            "class_code": entry["class_code"],
            "department": entry["department"],
            "semester": entry["semester"],
            "section": entry["section"],
            "subject_id": entry["subject_id"],
            "subject_code": entry["subject_code"],
            "subject_name": entry["subject_name"],
            "assigned_lecturer": assigned_lecturer,
            "live_session": live_session,
            "status": status,
        })

    return lecture_rows


@app.route("/")
@login_required
def index():
    if session.get("role") == "principal":
        return redirect(url_for("principal_dashboard"))
    elif session.get("role") == "lecturer":
        return redirect(url_for("lecturer_dashboard"))

    selected_date = request.args.get("date", date.today().isoformat())
    try:
        datetime.strptime(selected_date, "%Y-%m-%d")
    except ValueError:
        selected_date = date.today().isoformat()
    with db() as conn:
        user = conn.execute("SELECT * FROM users WHERE id=?", (session["user_id"],)).fetchone()
        assigned_dept_code = user["department"] if user else None
        if assigned_dept_code:
            departments = conn.execute("""SELECT d.id,d.code,d.name,
                COUNT(c.id) AS class_count
                FROM departments d LEFT JOIN classes c
                    ON upper(c.department)=upper(d.code) OR upper(c.department)=upper(d.name)
                WHERE upper(d.code)=upper(?) OR upper(d.name)=upper(?)
                GROUP BY d.id,d.code,d.name
                ORDER BY d.name COLLATE NOCASE""", (assigned_dept_code, assigned_dept_code)).fetchall()

    if not assigned_dept_code:
        session.clear()
        return render_template("forbidden.html"), 403

    data = dashboard_data(selected_date, "")
    if assigned_dept_code:
        filtered_rows = [r for r in data["rows"] if any(m["department"].casefold() == assigned_dept_code.casefold() for m in r["memberships"])]
        data["rows"] = filtered_rows
        data["total"] = len(filtered_rows)
        enrolled_present = sum(1 for r in filtered_rows if r["status"].casefold() in {"present", "late"})
        data["present"] = enrolled_present
        data["absent"] = max(data["total"] - enrolled_present, 0)
        data["rate"] = round(enrolled_present / data["total"] * 100) if data["total"] else 0

    recent_sessions = class_attendance_summaries(selected_date)[:5]
    if assigned_dept_code:
        recent_sessions = [s for s in recent_sessions if s["department"].casefold() == assigned_dept_code.casefold()]

    import threading
    scheduler_running = any(thread.name == "attendance-scheduler" and thread.is_alive()
                            for thread in threading.enumerate())

    return render_template("dashboard.html", data=data, selected_date=selected_date,
                           departments=departments,
                           recent_sessions=recent_sessions, scheduler_running=scheduler_running,
                           class_count=sum(row["class_count"] for row in departments),
                           admin_user=session.get("username", "hod"), display_name=session.get("display_name", "HOD"))


@app.get("/api/analytics")
@hod_department_required
def analytics_api(hod_department):
    days = []
    for i in range(13, -1, -1):
        d = date.today() - timedelta(days=i)
        info = dashboard_data(d.isoformat(), classes_by_roll={})
        days.append({"date": d.strftime("%d %b"), "present": info["present"], "absent": info["absent"], "rate": info["rate"]})
    month_labels, month_values = [], []
    today = date.today()
    for offset in range(5, -1, -1):
        year = today.year
        month = today.month - offset
        while month <= 0:
            month += 12
            year -= 1
        label = calendar.month_abbr[month]
        monthly_present = 0
        for d_text in all_days():
            d = datetime.strptime(d_text, "%Y-%m-%d").date()
            if d.year == year and d.month == month:
                monthly_present += sum(1 for x in load_attendance(d_text).values() if x["status"].casefold() in {"present", "late"})
        month_labels.append(label)
        month_values.append(monthly_present)
    return jsonify({"daily": days, "monthly_labels": month_labels, "monthly_present": month_values})


@app.route("/departments", methods=["GET", "POST"])
@hod_department_required
def department_management(hod_department):
    # HODs can only manage their assigned department
    if request.method == "POST":
        code = request.form.get("code", "").strip().upper()
        name = request.form.get("name", "").strip()
        description = request.form.get("description", "").strip()
        # Verify the department code matches the HOD's assigned department
        if code.casefold() != hod_department.casefold():
            flash("You can only manage your assigned department.", "error")
        elif not code or not name:
            flash("Enter both a department code and name.", "error")
        elif len(code) > 20 or len(name) > 120 or len(description) > 240:
            flash("A department field is too long.", "error")
        else:
            try:
                with db() as conn:
                    identities = {code.strip().casefold(), name.strip().casefold()}
                    conflicts = conn.execute("SELECT code,name FROM departments").fetchall()
                    if any(identities & {row["code"].strip().casefold(), row["name"].strip().casefold()}
                           for row in conflicts):
                        flash("Department code or name conflicts with another department. Use unique values.", "error")
                    else:
                        conn.execute("INSERT INTO departments(code,name,description,created_at) VALUES(?,?,?,?)",
                                     (code, name, description, datetime.now().isoformat(timespec="seconds")))
                        flash(f"Department {code} created.", "success")
                        return redirect(url_for("department_management"))
            except sqlite3.IntegrityError:
                flash("That department code already exists.", "error")
    with db() as conn:
        departments = conn.execute("""SELECT d.*,
            (SELECT COUNT(*) FROM classes c WHERE upper(c.department)=upper(d.code) OR upper(c.department)=upper(d.name)) AS class_count
            FROM departments d
            WHERE upper(d.code)=upper(?) OR upper(d.name)=upper(?)
            ORDER BY d.name COLLATE NOCASE""", (hod_department, hod_department)).fetchall()
    return render_template("departments.html", departments=departments,
                           admin_user=session.get("username", "hod"))


@app.get("/departments/<int:department_id>")
@hod_department_required
def department_dashboard(department_id, hod_department):
    with db() as conn:
        department = conn.execute("SELECT * FROM departments WHERE id=?", (department_id,)).fetchone()
        if not department:
            flash("Department not found.", "error")
            return redirect(url_for("index"))
        # Verify the department belongs to this HOD
        if department["code"].strip().casefold() != hod_department.strip().casefold() and department["name"].strip().casefold() != hod_department.strip().casefold():
            flash("You can only access your assigned department.", "error")
            return redirect(url_for("index"))
        classes = conn.execute("""SELECT c.*,
            (SELECT COUNT(*) FROM class_students cs WHERE cs.class_id=c.id) AS student_count,
            (SELECT COUNT(*) FROM subjects s WHERE s.class_id=c.id) AS subject_count,
            (SELECT COUNT(*) FROM timetable_entries t WHERE t.class_id=c.id) AS timetable_count,
            (SELECT COUNT(*) FROM attendance_sessions a WHERE a.class_id=c.id) AS session_count
            FROM classes c
            WHERE upper(c.department)=upper(?) OR upper(c.department)=upper(?)
            ORDER BY c.semester,c.section,c.academic_year,c.class_code""",
            (department["code"], department["name"])).fetchall()
    department_schedule = [row for row in _build_lecture_rows(date.today().isoformat())
                           if row["department"].strip().casefold() in
                           {department["code"].strip().casefold(), department["name"].strip().casefold()}]
    return render_template("department_dashboard.html", department=department, classes=classes,
                           department_schedule=department_schedule,
                           admin_user=session.get("username", "hod"))


@app.get("/principal/departments/<int:department_id>")
@role_required("principal")
def principal_department_dashboard(department_id):
    """Principal can view any department's workspace to manage it after creating an HOD."""
    with db() as conn:
        department = conn.execute("SELECT * FROM departments WHERE id=?", (department_id,)).fetchone()
        if not department:
            flash("Department not found.", "error")
            return redirect(url_for("principal_dashboard"))
        classes = conn.execute("""SELECT c.*,
            (SELECT COUNT(*) FROM class_students cs WHERE cs.class_id=c.id) AS student_count,
            (SELECT COUNT(*) FROM subjects s WHERE s.class_id=c.id) AS subject_count,
            (SELECT COUNT(*) FROM timetable_entries t WHERE t.class_id=c.id) AS timetable_count,
            (SELECT COUNT(*) FROM attendance_sessions a WHERE a.class_id=c.id) AS session_count
            FROM classes c
            WHERE upper(c.department)=upper(?) OR upper(c.department)=upper(?)
            ORDER BY c.semester,c.section,c.academic_year,c.class_code""",
            (department["code"], department["name"])).fetchall()
    department_schedule = [row for row in _build_lecture_rows(date.today().isoformat())
                           if row["department"].strip().casefold() in
                           {department["code"].strip().casefold(), department["name"].strip().casefold()}]
    return render_template("department_dashboard.html", department=department, classes=classes,
                           department_schedule=department_schedule,
                           admin_user=session.get("username", "principal"))


@app.route("/principal/departments/<int:department_id>/classes", methods=["GET", "POST"])
@role_required("principal")
def principal_class_management(department_id):
    """Principal can manage classes in any department."""
    with db() as conn:
        department = conn.execute("SELECT * FROM departments WHERE id=?", (department_id,)).fetchone()
    if not department:
        flash("Department not found.", "error")
        return redirect(url_for("principal_dashboard"))
    if request.method == "POST":
        class_code = request.form.get("class_code", "").strip().upper()
        section = request.form.get("section", "").strip().upper()
        academic_year = request.form.get("academic_year", "").strip()
        semester_text = request.form.get("semester", "").strip()
        semester_start_date = request.form.get("semester_start_date", "").strip()
        try:
            date.fromisoformat(semester_start_date)
        except ValueError:
            semester_start_date = ""
        if not all([class_code, section, academic_year, semester_text, semester_start_date]):
            flash("Complete all class fields, including the semester start date.", "error")
        elif any(len(value) > limit for value, limit in [(class_code, 40), (section, 20), (academic_year, 20)]):
            flash("One or more class fields are too long.", "error")
        else:
            try:
                semester = int(semester_text)
                if semester < 1 or semester > 8:
                    raise ValueError
                now = datetime.now().isoformat(timespec="seconds")
                with db() as conn:
                    conn.execute("INSERT INTO classes(class_code, department, semester, section, academic_year, semester_start_date, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?)",
                                 (class_code, department["code"], semester, section, academic_year, semester_start_date, now, now))
                flash(f"Class {class_code} created in {department['name']}.", "success")
                return redirect(url_for("principal_class_management", department_id=department_id))
            except ValueError:
                flash("Semester must be a number from 1 to 8.", "error")
            except sqlite3.IntegrityError:
                flash("That class code already exists. Use a unique class code.", "error")
    with db() as conn:
        classes = conn.execute("SELECT * FROM classes WHERE upper(department)=upper(?) OR upper(department)=upper(?) ORDER BY semester, section, academic_year, class_code",
                               (department["code"], department["name"])).fetchall()
    return render_template("class_management.html", classes=classes, department=department,
                           admin_user=session.get("username", "principal"))


@app.get("/principal/students")
@role_required("principal")
def principal_students_page():
    """Principal can view students across all departments, including those from legacy database."""
    department_code = request.args.get("branch", "").strip()
    with db() as conn:
        departments = conn.execute("SELECT code,name FROM departments ORDER BY name COLLATE NOCASE").fetchall()
        classes = conn.execute("SELECT id,class_code,department,semester,section FROM classes ORDER BY department,semester,section,class_code").fetchall()
        memberships = conn.execute("""SELECT cs.roll,c.id AS class_id,c.class_code,c.department,c.semester
            FROM class_students cs JOIN classes c ON c.id=cs.class_id
            ORDER BY c.department,c.class_code""").fetchall()

    if not department_code and departments:
        department_code = departments[0]["code"]

    department = next((d for d in departments if d["code"].casefold() == department_code.casefold() or d["name"].casefold() == department_code.casefold()), None)
    selected_branch_name = department["name"] if department else ""
    branch_values = {department_code.casefold()} if department_code else set()
    visible_classes = [c for c in classes if c["department"].strip().casefold() in branch_values] if branch_values else classes

    loaded_students = load_students()

    # Get student rolls from legacy database for the selected department
    legacy_rolls = set()
    if department_code:
        legacy_rolls = registered_student_rolls_for_department(department_code)

    # Merge legacy students into loaded_students
    if legacy_rolls:
        # We need to fetch details from legacy database for these rolls
        try:
            legacy_conn = sqlite3.connect(LEGACY_ATTENDANCE_DB, timeout=3)
            legacy_conn.row_factory = sqlite3.Row
            placeholders = ",".join("?" for _ in legacy_rolls)
            legacy_rows = legacy_conn.execute(f"""SELECT st.roll_number, st.full_name
                FROM students st
                WHERE st.roll_number IN ({placeholders}) AND st.is_active=1""",
                tuple(legacy_rolls)).fetchall()
            for row in legacy_rows:
                roll = str(row["roll_number"])
                if roll not in loaded_students:
                    loaded_students[roll] = {"roll": roll, "name": row["full_name"], "enrolled": False}
        except sqlite3.Error:
            pass
        finally:
            if "legacy_conn" in locals() and legacy_conn:
                legacy_conn.close()

    selected_semester = request.args.get("semester", "").strip()
    if selected_semester not in {str(number) for number in range(1, 9)}:
        selected_semester = ""
    semester_counts = {str(number): set() for number in range(1, 9)}
    for membership in memberships:
        if membership["roll"] not in loaded_students:
            continue
        if department_code and membership["department"].strip().casefold() not in branch_values:
            continue
        semester_counts[str(membership["semester"])].add(membership["roll"])
    if selected_semester:
        visible_classes = [c for c in visible_classes if str(c["semester"]) == selected_semester]

    selected_class_text = request.args.get("class_id", "").strip()
    selected_class = next((c for c in visible_classes if str(c["id"]) == selected_class_text), None)

    # Build classes_by_roll for memberships
    classes_by_roll = defaultdict(list)
    for membership in memberships:
        classes_by_roll[membership["roll"]].append({
            "class_id": membership["class_id"], "class_code": membership["class_code"],
            "department": membership["department"], "semester": membership["semester"],
        })

    # Build students list with memberships
    students = []
    for student in loaded_students.values():
        student["memberships"] = classes_by_roll.get(student["roll"], [])
        # Only filter by class/semester/department if student actually has memberships
        # Legacy students without dashboard DB memberships should still be visible
        if selected_class and student["memberships"] and not any(m["class_id"] == selected_class["id"] for m in student["memberships"]):
            continue
        if selected_semester and student["memberships"] and not any(str(m["semester"]) == selected_semester for m in student["memberships"]):
            continue
        if department_code and student["memberships"] and not any(m["department"].strip().casefold() in branch_values for m in student["memberships"]):
            continue
        students.append(student)
    students.sort(key=lambda s: (s["name"].casefold(), s["roll"]))

    # Convert semester_counts to counts
    semester_counts_display = {key: len(value) for key, value in semester_counts.items()}

    return render_template("students.html",
                           students=students,
                           departments=departments,
                           visible_classes=visible_classes,
                           selected_branch=department_code,
                           selected_branch_name=selected_branch_name,
                           selected_class_text=selected_class_text,
                           selected_semester=selected_semester,
                           semester_counts=semester_counts_display,
                           admin_user=session.get("username", "principal"))


@app.route("/principal/lecturers", methods=["GET", "POST"])
@role_required("principal")
def principal_lecturers_page():
    """Principal can manage lecturers across all departments."""
    if request.method == "POST":
        action = request.form.get("action", "create")
        now = datetime.now().isoformat(timespec="seconds")
        if action == "create":
            username = request.form.get("username", "").strip()
            display_name = request.form.get("display_name", "").strip()
            password = request.form.get("password", "")
            if not username or not display_name or len(username) > 80 or len(display_name) > 120:
                flash("Enter a valid username and full name.", "error")
            elif not password_meets_policy(password):
                flash("Password must be at least 6 characters and include uppercase and lowercase letters, a number, and a special character.", "error")
            else:
                try:
                    with db() as conn:
                        conn.execute("INSERT INTO users(username,password_hash,role,display_name,created_at) VALUES(?,?,?,?,?)",
                                     (username, generate_password_hash(password), "lecturer", display_name, now))
                    audit("lecturer_created", "user", username, display_name)
                    flash(f"Lecturer account '{username}' created.", "success")
                except sqlite3.IntegrityError:
                    flash("That username already exists.", "error")
        elif action == "assign":
            try:
                user_id = int(request.form.get("user_id", ""))
                class_id = int(request.form.get("class_id", ""))
                subject_text = request.form.get("subject_id", "").strip()
                subject_id = int(subject_text) if subject_text else None
                with db() as conn:
                    user = conn.execute("SELECT id,role FROM users WHERE id=?", (user_id,)).fetchone()
                    class_row = conn.execute("SELECT id FROM classes WHERE id=?", (class_id,)).fetchone()
                    subject = conn.execute("SELECT id,class_id FROM subjects WHERE id=?", (subject_id,)).fetchone() if subject_id else None
                    if not user or user["role"] != "lecturer" or not class_row:
                        raise ValueError("Choose a valid lecturer and class.")
                    if subject_id and (not subject or subject["class_id"] != class_id):
                        raise ValueError("The selected subject does not belong to that class.")
                    exists = conn.execute("SELECT id FROM lecturer_assignments WHERE user_id=? AND class_id=? AND COALESCE(subject_id,0)=COALESCE(?,0)",
                                          (user_id, class_id, subject_id)).fetchone()
                    if exists:
                        raise ValueError("This assignment already exists.")
                    conn.execute("INSERT INTO lecturer_assignments(user_id,class_id,subject_id,assigned_at) VALUES(?,?,?,?)",
                                 (user_id, class_id, subject_id, now))
                audit("lecturer_assigned", "assignment", user_id, f"Class {class_id}, Subject {subject_id}")
                flash("Lecturer assigned.", "success")
            except (ValueError, sqlite3.Error) as e:
                flash(str(e) or "Invalid assignment.", "error")
        elif action == "unassign":
            try:
                assign_id = int(request.form.get("assign_id", ""))
                with db() as conn:
                    conn.execute("DELETE FROM lecturer_assignments WHERE id=?", (assign_id,))
                flash("Assignment removed.", "success")
            except (ValueError, sqlite3.Error):
                flash("Invalid assignment ID.", "error")
    with db() as conn:
        lecturers = conn.execute("SELECT id,username,display_name,created_at FROM users WHERE role='lecturer' ORDER BY display_name").fetchall()
        classes = conn.execute("SELECT id,class_code,department,semester,section,academic_year FROM classes ORDER BY department,semester,section,class_code").fetchall()
        assignments = conn.execute("""SELECT la.id,la.user_id,u.display_name AS lecturer_name,la.class_id,c.class_code,c.department,c.semester,c.section,
            s.name AS subject_name,s.code AS subject_code
            FROM lecturer_assignments la
            JOIN users u ON u.id=la.user_id
            JOIN classes c ON c.id=la.class_id
            LEFT JOIN subjects s ON s.id=la.subject_id AND s.class_id=la.class_id
            ORDER BY c.department,c.class_code,u.display_name""").fetchall()
    return render_template("lecturers.html", lecturers=lecturers, classes=classes,
                           assignments=assignments, admin_user=session.get("username", "principal"))


@app.route("/principal/timetable", methods=["GET", "POST"])
@role_required("principal")
def principal_timetable_page():
    """Principal can import/view timetable for any department."""
    department_id_text = request.values.get("department_id", "").strip()
    department = None
    with db() as conn:
        departments = conn.execute("SELECT * FROM departments ORDER BY name COLLATE NOCASE").fetchall()
        if department_id_text:
            try:
                department_id = int(department_id_text)
            except ValueError:
                flash("Invalid department.", "error")
                return redirect(url_for("principal_dashboard"))
            department = conn.execute("SELECT * FROM departments WHERE id=?", (department_id,)).fetchone()
            if not department:
                flash("Department not found.", "error")
                return redirect(url_for("principal_dashboard"))
        elif departments:
            department = departments[0]

    if request.method == "POST":
        if not department:
            flash("Select a department before importing a timetable.", "error")
            return redirect(url_for("principal_timetable_page"))
        upload = request.files.get("timetable_file")
        if not upload or not upload.filename:
            flash("Choose a CSV or XLSX timetable file.", "error")
        else:
            try:
                rows = parse_timetable_upload(upload)
                if department:
                    with db() as conn:
                        department_class_ids = {row[0] for row in conn.execute(
                            "SELECT id FROM classes WHERE upper(department)=upper(?) OR upper(department)=upper(?)",
                            (department["code"], department["name"])).fetchall()}
                    valid_rows = [r for r in rows if r.get("class_id") in department_class_ids]
                    if not valid_rows:
                        flash("No timetable rows matched classes in this department. Check class codes in the file.", "error")
                    else:
                        upsert_timetable(valid_rows, department["code"])
                        flash(f"Timetable imported for {department['name']} ({len(valid_rows)} entries).", "success")
            except Exception as e:
                flash(f"Failed to import timetable: {e}", "error")
        return redirect(url_for("principal_timetable_page", department_id=department["id"] if department else ""))

    # Build department schedule for display
    department_schedule = []
    if department:
        today = date.today().isoformat()
        department_schedule = [row for row in _build_lecture_rows(today)
                               if row["department"].strip().casefold() in
                               {department["code"].strip().casefold(), department["name"].strip().casefold()}]

    with db() as conn:
        departments = conn.execute("SELECT * FROM departments ORDER BY name COLLATE NOCASE").fetchall()
    return render_template("timetable.html", department=department, departments=departments,
                           department_schedule=department_schedule,
                           admin_user=session.get("username", "principal"))


@app.post("/departments/<int:department_id>/edit")
@hod_department_required
def edit_department(department_id, hod_department):
    code = request.form.get("code", "").strip().upper()
    name = request.form.get("name", "").strip()
    description = request.form.get("description", "").strip()
    if not code or not name or len(code) > 20 or len(name) > 120 or len(description) > 240:
        flash("Enter valid department details (code/name required).", "error")
    else:
        try:
            with db() as conn:
                old = conn.execute("SELECT code,name FROM departments WHERE id=?", (department_id,)).fetchone()
                if not old:
                    flash("Department not found.", "error")
                else:
                    identities = {code.strip().casefold(), name.strip().casefold()}
                    conflicts = conn.execute("SELECT code,name FROM departments WHERE id<>?", (department_id,)).fetchall()
                    if any(identities & {row["code"].strip().casefold(), row["name"].strip().casefold()}
                           for row in conflicts):
                        flash("Department code or name conflicts with another department. Use unique values.", "error")
                    else:
                        old_code, old_name = old["code"], old["name"]
                        conn.execute("UPDATE departments SET code=?, name=?, description=? WHERE id=?",
                                     (code, name, description, department_id))
                        old_identifiers = {old_code.strip().upper(), old_name.strip().upper()}
                        placeholders = ",".join("?" for _ in old_identifiers)
                        conn.execute(f"UPDATE classes SET department=?, updated_at=? WHERE upper(trim(department)) IN ({placeholders})",
                                     (code, datetime.now().isoformat(timespec="seconds"), *old_identifiers))
                        flash("Department updated.", "success")
        except sqlite3.IntegrityError:
            flash("That department code is already in use.", "error")
    return redirect(url_for("department_management"))


@app.post("/departments/<int:department_id>/delete")
@hod_department_required
def delete_department(department_id, hod_department):
    with db() as conn:
        department = conn.execute("SELECT * FROM departments WHERE id=?", (department_id,)).fetchone()
        if not department:
            flash("Department not found.", "error")
        else:
            count = conn.execute("SELECT COUNT(*) FROM classes WHERE upper(department)=upper(?) OR upper(department)=upper(?)",
                                 (department["code"], department["name"])).fetchone()[0]
            if count:
                flash("This department still has classes. Move or delete its classes before deleting the department.", "error")
            else:
                conn.execute("DELETE FROM departments WHERE id=?", (department_id,))
                flash("Department deleted.", "success")
    return redirect(url_for("department_management"))


@app.route("/departments/<int:department_id>/classes", methods=["GET", "POST"])
@hod_department_required
def class_management(department_id, hod_department):
    with db() as conn:
        department = conn.execute("SELECT * FROM departments WHERE id=?", (department_id,)).fetchone()
    if not department:
        flash("Department not found.", "error")
        return redirect(url_for("department_management"))
    # Verify the department belongs to this HOD
    if department["code"].strip().casefold() != hod_department.strip().casefold() and department["name"].strip().casefold() != hod_department.strip().casefold():
        flash("You can only manage your assigned department.", "error")
        return redirect(url_for("index"))
    if request.method == "POST":
        class_code = request.form.get("class_code", "").strip().upper()
        section = request.form.get("section", "").strip().upper()
        academic_year = request.form.get("academic_year", "").strip()
        semester_text = request.form.get("semester", "").strip()
        semester_start_date = request.form.get("semester_start_date", "").strip()
        try:
            date.fromisoformat(semester_start_date)
        except ValueError:
            semester_start_date = ""
        if not all([class_code, section, academic_year, semester_text, semester_start_date]):
            flash("Complete all class fields, including the semester start date.", "error")
        elif any(len(value) > limit for value, limit in [(class_code, 40), (section, 20), (academic_year, 20)]):
            flash("One or more class fields are too long.", "error")
        else:
            try:
                semester = int(semester_text)
                if semester < 1 or semester > 8:
                    raise ValueError
                now = datetime.now().isoformat(timespec="seconds")
                with db() as conn:
                    conn.execute("INSERT INTO classes(class_code, department, semester, section, academic_year, semester_start_date, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?)",
                                 (class_code, department["code"], semester, section, academic_year, semester_start_date, now, now))
                flash(f"Class {class_code} created in {department['name']}.", "success")
                return redirect(url_for("class_management", department_id=department_id))
            except ValueError:
                flash("Semester must be a number from 1 to 8.", "error")
            except sqlite3.IntegrityError:
                flash("That class code already exists. Use a unique class code.", "error")
    with db() as conn:
        classes = conn.execute("SELECT * FROM classes WHERE upper(department)=upper(?) OR upper(department)=upper(?) ORDER BY semester, section, academic_year, class_code",
                               (department["code"], department["name"])).fetchall()
    return render_template("class_management.html", classes=classes, department=department,
                           admin_user=session.get("username", "hod"))


@app.get("/classes/<int:class_id>")
@class_access_required
def class_dashboard(class_id):
    allowed_subject_ids = lecturer_subject_scope(class_id)
    recent_scope_sql, scope_params = subject_scope_clause("a.subject_id", allowed_subject_ids)
    date_sql, date_params, start_date, end_date = attendance_date_filter("a.session_date")
    with db() as conn:
        class_record = conn.execute("SELECT * FROM classes WHERE id=?", (class_id,)).fetchone()
        if not class_record:
            flash("Class not found.", "error")
            return redirect(url_for("department_management"))
        department = conn.execute("SELECT * FROM departments WHERE upper(code)=upper(?) OR upper(name)=upper(?) LIMIT 1",
                                  (class_record["department"], class_record["department"])).fetchone()
        student_count = conn.execute("SELECT COUNT(*) FROM class_students WHERE class_id=?", (class_id,)).fetchone()[0]
        assigned_rolls = [r[0] for r in conn.execute("SELECT roll FROM class_students WHERE class_id=?", (class_id,))]

        # Build recent attendance activity for this class
        recent_sessions = conn.execute("""SELECT a.*, s.code AS subject_code, s.name AS subject_name
            FROM attendance_sessions a JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id
            WHERE a.class_id=?""" + recent_scope_sql + " ORDER BY a.session_date DESC, a.start_time DESC LIMIT 10",
            (class_id, *scope_params)).fetchall()

        recent_activity = []
        for s_row in recent_sessions:
            records = conn.execute("SELECT roll, status FROM attendance_records WHERE session_id=?", (s_row["id"],)).fetchall()
            rec_map = {r["roll"]: r["status"] for r in records}
            pres_cnt = sum(1 for roll in assigned_rolls if rec_map.get(roll) in ("Present", "Late"))
            abs_cnt = len(assigned_rolls) - pres_cnt
            recent_activity.append({
                "id": s_row["id"],
                "subject_code": s_row["subject_code"],
                "subject_name": s_row["subject_name"],
                "session_date": s_row["session_date"],
                "time": f"{s_row['start_time']}–{s_row['end_time']}",
                "status": s_row["status"],
                "present_count": pres_cnt,
                "absent_count": abs_cnt,
            })

        # Aggregate statistics
        total_sessions = conn.execute("SELECT COUNT(*) FROM attendance_sessions a WHERE a.class_id=? AND a.status='completed'" +
                                      date_sql + subject_scope_clause("a.subject_id", allowed_subject_ids)[0],
                                      (class_id, *date_params, *scope_params)).fetchone()[0]
        status_counts = {}
        if total_sessions > 0:
            records_scope_sql, _ = subject_scope_clause("s.subject_id", allowed_subject_ids)
            records_date_sql, _, _, _ = attendance_date_filter("s.session_date")
            status_rows = conn.execute("""SELECT r.status, COUNT(*) AS count
                FROM attendance_records r
                JOIN attendance_sessions s ON s.id=r.session_id
                JOIN class_students cs ON cs.class_id=s.class_id AND cs.roll=r.roll
                WHERE s.class_id=? AND s.status='completed'""" + records_date_sql + records_scope_sql +
                " GROUP BY r.status", (class_id, *date_params, *scope_params)).fetchall()
            status_counts = {row["status"].casefold(): row["count"] for row in status_rows}
        total_present = status_counts.get("present", 0) + status_counts.get("late", 0)
        total_absent = status_counts.get("absent", 0)
        total_excused = status_counts.get("excused", 0)
        marked_count = sum(status_counts.get(status, 0) for status in ("present", "late", "absent", "excused"))
        total_unmarked = max(0, student_count * total_sessions - marked_count)
        overall_stats = {"total_sessions": total_sessions, "total_present": total_present,
                         "total_absent": total_absent, "total_excused": total_excused,
                         "total_unmarked": total_unmarked, "total_students": student_count}

    class_schedule = [row for row in _build_lecture_rows(date.today().isoformat())
                      if row["class_id"] == class_id]
    if allowed_subject_ids is not None:
        class_schedule = [row for row in class_schedule if row["subject_id"] in allowed_subject_ids]

    return render_template("class_dashboard.html", class_record=class_record, department=department,
                           student_count=student_count, admin_user=session.get("username", "hod"),
                           user_role=session.get("role", "hod"), class_schedule=class_schedule,
                           recent_activity=recent_activity, overall_stats=overall_stats,
                           start_date=start_date, end_date=end_date)


@app.route("/classes/<int:class_id>/students", methods=["GET", "POST"])
@class_access_required
def class_students(class_id):
    if request.method == "POST" and session.get("role") != "hod":
        return render_template("forbidden.html"), 403
    all_students = load_students()
    with db() as conn:
        class_record = conn.execute("SELECT * FROM classes WHERE id=?", (class_id,)).fetchone()
        if not class_record:
            flash("Class not found.", "error")
            return redirect(url_for("department_management"))
        eligible_rolls = registered_student_rolls_for_department(class_record["department"])
        if request.method == "POST":
            roll = request.form.get("roll", "").strip()
            if roll not in all_students or roll not in eligible_rolls:
                flash("Choose a registered student from this class's branch.", "error")
            else:
                other_branches = conn.execute("""SELECT DISTINCT c.department
                    FROM class_students cs JOIN classes c ON c.id=cs.class_id
                    WHERE cs.roll=? AND cs.class_id<>?""", (roll, class_id)).fetchall()
                if any(str(row["department"]).strip().casefold() !=
                       str(class_record["department"]).strip().casefold() for row in other_branches):
                    flash("This student is already assigned to a different branch. Remove that membership before assigning them here.", "error")
                else:
                    try:
                        conn.execute("INSERT INTO class_students(class_id, roll, assigned_at) VALUES(?,?,?)",
                                     (class_id, roll, datetime.now().isoformat(timespec="seconds")))
                        flash(f"{all_students[roll]['name']} assigned to {class_record['class_code']}.", "success")
                    except sqlite3.IntegrityError:
                        flash("That student is already assigned to this class.", "error")
            return redirect(url_for("class_students", class_id=class_id))
        rows = conn.execute("SELECT roll, assigned_at FROM class_students WHERE class_id=? ORDER BY roll", (class_id,)).fetchall()
    assigned = []
    for row in rows:
        student = all_students.get(row["roll"], {"roll": row["roll"], "name": "Student record not found", "enrolled": False})
        assigned.append({**student, "assigned_at": row["assigned_at"]})
    unassigned = [student for roll, student in sorted(all_students.items(), key=lambda item: (item[1]["name"].casefold(), item[0]))
                  if roll in eligible_rolls
                  if not any(s["roll"] == roll for s in assigned)]
    return render_template("class_students.html", class_record=class_record, students=assigned,
                           unassigned=unassigned, admin_user=session.get("username", "hod"),
                           user_role=session.get("role", "hod"))


@app.post("/classes/<int:class_id>/students/<path:roll>/remove")
@role_required("hod")
def remove_class_student(class_id, roll):
    with db() as conn:
        conn.execute("DELETE FROM class_students WHERE class_id=? AND roll=?", (class_id, roll))
    flash("Student removed from this class. Their face record has not been deleted.", "success")
    return redirect(url_for("class_students", class_id=class_id))


@app.post("/classes/<int:class_id>/edit")
@role_required("hod")
def edit_class(class_id):
    class_code = request.form.get("class_code", "").strip().upper()
    department = request.form.get("department", "").strip().upper()
    section = request.form.get("section", "").strip().upper()
    academic_year = request.form.get("academic_year", "").strip()
    semester_text = request.form.get("semester", "").strip()
    semester_start_date = request.form.get("semester_start_date", "").strip()
    try:
        date.fromisoformat(semester_start_date)
    except ValueError:
        semester_start_date = ""
    if not all([class_code, department, section, academic_year, semester_text, semester_start_date]):
        flash("Complete all class fields, including the semester start date.", "error")
    elif any(len(value) > limit for value, limit in [(class_code, 40), (department, 80), (section, 20), (academic_year, 20)]):
        flash("One or more class fields are too long.", "error")
    else:
        try:
            semester = int(semester_text)
            if semester < 1 or semester > 8:
                raise ValueError
            with db() as conn:
                existing = conn.execute("SELECT department FROM classes WHERE id=?", (class_id,)).fetchone()
                if not existing:
                    flash("Class not found.", "error")
                elif existing["department"].strip().casefold() != department.casefold():
                    assigned_rolls = [row[0] for row in conn.execute(
                        "SELECT roll FROM class_students WHERE class_id=?", (class_id,)
                    )]
                    eligible_rolls = registered_student_rolls_for_department(department)
                    if any(roll not in eligible_rolls for roll in assigned_rolls):
                        flash("This class cannot move to another branch while it has students registered to a different branch. Remove or correct those class assignments first.", "error")
                    else:
                        conn.execute("UPDATE classes SET class_code=?, department=?, semester=?, section=?, academic_year=?, semester_start_date=?, updated_at=? WHERE id=?",
                                     (class_code, department, semester, section, academic_year, semester_start_date, datetime.now().isoformat(timespec="seconds"), class_id))
                        flash(f"Class {class_code} updated.", "success")
                else:
                    conn.execute("UPDATE classes SET class_code=?, department=?, semester=?, section=?, academic_year=?, semester_start_date=?, updated_at=? WHERE id=?",
                                 (class_code, department, semester, section, academic_year, semester_start_date, datetime.now().isoformat(timespec="seconds"), class_id))
                    flash(f"Class {class_code} updated.", "success")
        except ValueError:
            flash("Semester must be a number from 1 to 8.", "error")
        except sqlite3.IntegrityError:
            flash("That class code is already in use by another class.", "error")
    return redirect(url_for("department_management"))


@app.post("/classes/<int:class_id>/delete")
@role_required("hod")
def delete_class(class_id):
    with db() as conn:
        result = conn.execute("DELETE FROM classes WHERE id=?", (class_id,))
    flash("Class deleted." if result.rowcount else "Class not found.", "success" if result.rowcount else "error")
    return redirect(url_for("department_management"))


@app.get("/students")
@hod_department_required
def students_page(hod_department):
    with db() as conn:
        # Only show the HOD's assigned department
        departments = conn.execute("SELECT code,name FROM departments WHERE upper(code)=upper(?) OR upper(name)=upper(?) ORDER BY name COLLATE NOCASE", (hod_department, hod_department)).fetchall()
        classes = conn.execute("SELECT id,class_code,department,semester,section FROM classes WHERE upper(department)=upper(?) OR upper(department)=upper(?) ORDER BY department,semester,section,class_code", (hod_department, hod_department)).fetchall()
        memberships = conn.execute("""SELECT cs.roll,c.id AS class_id,c.class_code,c.department,c.semester
            FROM class_students cs JOIN classes c ON c.id=cs.class_id
            WHERE upper(c.department)=upper(?) OR upper(c.department)=upper(?)
            ORDER BY c.department,c.class_code""", (hod_department, hod_department)).fetchall()

    # Force the selected branch to be the HOD's department
    selected_branch = hod_department
    department = next((d for d in departments if d["code"].casefold() == hod_department.casefold() or d["name"].casefold() == hod_department.casefold()), None)
    if not department:
        flash("Department not found.", "error")
        return redirect(url_for("index"))
    selected_branch_name = department["name"] if department else ""
    visible_classes = classes
    branch_values = {hod_department.casefold()}
    visible_classes = [c for c in classes if c["department"].strip().casefold() in branch_values]

    loaded_students = load_students()
    selected_semester = request.args.get("semester", "").strip()
    if selected_semester not in {str(number) for number in range(1, 9)}:
        selected_semester = ""
    semester_counts = {str(number): set() for number in range(1, 9)}
    for membership in memberships:
        if membership["roll"] not in loaded_students:
            continue
        if department and membership["department"].strip().casefold() not in branch_values:
            continue
        semester_counts[str(membership["semester"])].add(membership["roll"])
    if selected_semester:
        visible_classes = [c for c in visible_classes if str(c["semester"]) == selected_semester]

    selected_class_text = request.args.get("class_id", "").strip()
    selected_class = next((c for c in visible_classes if str(c["id"]) == selected_class_text), None)
    if not selected_class:
        selected_class_text = ""

    classes_by_roll = defaultdict(list)
    for membership in memberships:
        classes_by_roll[membership["roll"]].append({
            "class_id": membership["class_id"], "class_code": membership["class_code"],
            "department": membership["department"], "semester": membership["semester"],
        })

    students = []
    for student in loaded_students.values():
        student["memberships"] = classes_by_roll.get(student["roll"], [])
        if selected_class and not any(m["class_id"] == selected_class["id"] for m in student["memberships"]):
            continue
        if selected_semester and not any(str(m["semester"]) == selected_semester for m in student["memberships"]):
            continue
        if department and not any(m["department"].strip().casefold() in branch_values for m in student["memberships"]):
            continue
        students.append(student)
    students.sort(key=lambda s: (s["name"].casefold(), s["roll"]))
    return render_template("students.html", students=students, departments=departments,
                           visible_classes=visible_classes, selected_branch=selected_branch,
                           selected_branch_name=selected_branch_name,
                           selected_class_text=selected_class_text, selected_semester=selected_semester,
                           semester_counts={key: len(value) for key, value in semester_counts.items()},
                           admin_user=session.get("admin_user", "admin"))


@app.post("/students/add")
@hod_department_required
def add_student(hod_department):
    roll = request.form.get("roll", "").strip()
    name = request.form.get("name", "").strip()
    if not roll or not name:
        flash("Enter both roll number and student name.", "error")
    elif len(roll) > 80 or len(name) > 120:
        flash("Roll number or name is too long.", "error")
    elif roll in load_students():
        flash("That roll number already exists.", "error")
    else:
        with db() as conn:
            conn.execute("INSERT OR REPLACE INTO pending_students(roll, full_name, created_at) VALUES(?,?,?)",
                         (roll, name, datetime.now().isoformat(timespec="seconds")))
        flash("Student added as pending enrollment. Register their face in your existing student manager before recognition can mark attendance.", "success")
    return redirect(url_for("students_page"))


@app.post("/students/<path:roll>/edit")
@hod_department_required
def edit_student(roll, hod_department):
    name = request.form.get("name", "").strip()
    students = load_students()
    if roll not in students:
        flash("Student not found.", "error")
    elif not name:
        flash("Name cannot be empty.", "error")
    elif len(name) > 120:
        flash("Name is too long.", "error")
    else:
        if students[roll]["enrolled"]:
            with db() as conn:
                conn.execute("INSERT OR REPLACE INTO student_overrides(roll, display_name, updated_at) VALUES(?,?,?)",
                             (roll, name, datetime.now().isoformat(timespec="seconds")))
        else:
            with db() as conn:
                conn.execute("UPDATE pending_students SET full_name=? WHERE roll=?", (name, roll))
        flash("Student display name updated.", "success")
    return redirect(url_for("students_page"))


@app.post("/students/<path:roll>/delete")
@hod_department_required
def delete_student(roll, hod_department):
    # Delete only dashboard metadata/pending records; never mutate the face embedding file.
    with db() as conn:
        conn.execute("DELETE FROM student_overrides WHERE roll=?", (roll,))
        conn.execute("DELETE FROM pending_students WHERE roll=?", (roll,))
    flash("Dashboard override/pending entry removed. Face-enrolled students remain in the recognition database.", "success")
    return redirect(url_for("students_page"))


@app.get("/student/<path:roll>")
@hod_department_required
def student_report(roll, hod_department):
    students = load_students()
    if roll not in students:
        flash("Student was not found.", "error")
        return redirect(url_for("students_page"))
    stats = student_attendance_stats(roll)
    return render_template("student_report.html", student=students[roll], stats=stats, history=stats["records"],
                           admin_user=session.get("admin_user", "admin"))


def _spreadsheet_safe(value):
    """Keep untrusted text from being evaluated as a formula by spreadsheet apps."""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def _ordered_attendance_rows(headers, rows):
    """Put students who attended at the top while preserving order within each status."""
    status_index = next((i for i, value in enumerate(headers) if str(value).strip().lower() == "status"), None)
    if status_index is None:
        return list(rows), None

    order = {"present": 0, "late": 1, "excused": 2, "absent": 3, "absent / not marked": 4}
    ordered_rows = sorted(list(rows), key=lambda row: order.get(str(row[status_index]).strip().lower(), 5))
    return ordered_rows, status_index


def _csv_download(headers, rows, filename):
    rows, _ = _ordered_attendance_rows(headers, rows)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(headers)
    writer.writerows([_spreadsheet_safe(value) for value in row] for row in rows)
    return Response("\ufeff" + output.getvalue(), mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


def _excel_download(headers, rows, sheet_name, filename):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment

    rows, status_index = _ordered_attendance_rows(headers, rows)
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name[:31]
    ws.append(headers)
    for row in rows:
        ws.append([_spreadsheet_safe(value) for value in row])
    if status_index is not None:
        for row_index, row in enumerate(rows, start=2):
            status = str(row[status_index]).strip().lower()
            fill_color = "E8F5E9" if status == "present" else "FFF8E1" if status == "late" else None
            if fill_color:
                for cell in ws[row_index]:
                    cell.fill = PatternFill("solid", fgColor=fill_color)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="263D63")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for column in ws.columns:
        letter = column[0].column_letter
        longest = max((len(str(cell.value or "")) for cell in column), default=10)
        ws.column_dimensions[letter].width = min(max(longest + 3, 12), 42)
        for cell in column[1:]:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    out = io.BytesIO()
    wb.save(out)
    out.seek(0)
    return send_file(out, as_attachment=True, download_name=filename,
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def _pdf_download(title, subtitle, headers, rows, filename):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_LEFT
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer

    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=landscape(A4), rightMargin=28, leftMargin=28,
                            topMargin=34, bottomMargin=34)
    styles = getSampleStyleSheet()
    body = ParagraphStyle("ExportCell", parent=styles["BodyText"], fontName="Helvetica",
                          fontSize=7.5, leading=9, alignment=TA_LEFT, spaceAfter=0)
    head = ParagraphStyle("ExportHead", parent=body, fontName="Helvetica-Bold",
                          textColor=colors.white)
    rows, status_index = _ordered_attendance_rows(headers, rows)
    if status_index is not None:
        present_count = sum(str(row[status_index]).strip().lower() == "present" for row in rows)
        late_count = sum(str(row[status_index]).strip().lower() == "late" for row in rows)
        counts = f"Present: {present_count} | Late: {late_count} | Present rows green; Late rows amber"
        subtitle = f"{subtitle} | {counts}" if subtitle else counts
    table_data = [[Paragraph(escape(str(value)), head) for value in headers]]
    for row in rows:
        table_data.append([Paragraph(escape(str(value if value is not None else "")), body) for value in row])
    usable_width = landscape(A4)[0] - 56
    table = Table(table_data, colWidths=[usable_width / len(headers)] * len(headers), repeatRows=1,
                  hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263D63")),
        ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#D9DFE9")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7FB")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    if status_index is not None:
        for row_index, row in enumerate(rows, start=1):
            status = str(row[status_index]).strip().lower()
            fill_color = "#E8F5E9" if status == "present" else "#FFF8E1" if status == "late" else None
            if fill_color:
                table.setStyle(TableStyle([("BACKGROUND", (0, row_index), (-1, row_index), colors.HexColor(fill_color))]))
    elements = [Paragraph(escape(title), styles["Title"])]
    if subtitle:
        elements.extend([Paragraph(escape(subtitle), styles["Normal"]), Spacer(1, 12)])
    elements.append(table)
    def draw_page(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#68758C"))
        canvas.drawRightString(document.pagesize[0] - 28, 18, f"Page {document.page}")
        canvas.restoreState()
    doc.build(elements, onFirstPage=draw_page, onLaterPages=draw_page)
    out.seek(0)
    return send_file(out, as_attachment=True, download_name=filename, mimetype="application/pdf")


@app.get("/export")
@hod_department_required
def export_csv(hod_department):
    selected_date = request.args.get("date", date.today().isoformat())
    data = dashboard_data(selected_date, request.args.get("q", "").strip(),
                          branch=hod_department,
                          class_id=request.args.get("record_class_id", "").strip())
    headers = ["Date", "Roll Number", "Student Name", "Class / Section", "Time", "Status"]
    rows = [[selected_date, row["roll"], row["name"], row["class_name"], row["time"], row["status"]]
            for row in data["rows"]]
    return _csv_download(headers, rows, f"attendance_report_{selected_date}.csv")


@app.get("/export.xlsx")
@hod_department_required
def export_excel(hod_department):
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        flash("Excel export needs openpyxl. Run: python -m pip install openpyxl", "error")
        return redirect(url_for("index"))
    selected_date = request.args.get("date", date.today().isoformat())
    data = dashboard_data(selected_date, request.args.get("q", "").strip(),
                          branch=hod_department,
                          class_id=request.args.get("record_class_id", "").strip())
    headers = ["Date", "Roll Number", "Student Name", "Class / Section", "Time", "Status"]
    rows = [[selected_date, row["roll"], row["name"], row["class_name"], row["time"], row["status"]]
            for row in data["rows"]]
    return _excel_download(headers, rows, "Attendance", f"attendance_report_{selected_date}.xlsx")


@app.get("/export.pdf")
@hod_department_required
def export_pdf(hod_department):
    try:
        import reportlab  # noqa: F401
    except ImportError:
        flash("PDF export needs reportlab. Run: python -m pip install reportlab", "error")
        return redirect(url_for("index"))
    selected_date = request.args.get("date", date.today().isoformat())
    data = dashboard_data(selected_date, request.args.get("q", "").strip(),
                          branch=hod_department,
                          class_id=request.args.get("record_class_id", "").strip())
    headers = ["Date", "Roll Number", "Student Name", "Class / Section", "Time", "Status"]
    rows = [[selected_date, row["roll"], row["name"], row["class_name"], row["time"], row["status"]]
            for row in data["rows"]]
    summary = f"Present: {data['present']} | Absent: {data['absent']} | Rate: {data['rate']}%"
    return _pdf_download("Smart Attendance Report", f"Date: {selected_date} | {summary}", headers, rows,
                         f"attendance_report_{selected_date}.pdf")


@app.post("/start-attendance")
@hod_department_required
def start_attendance(hod_department):
    script = BASE_DIR / "class_attendance.py"
    try:
        sync_web_classes_to_desktop_db()
        process_id, _log_path = launch_desktop_script(script)
        flash(f"Class Attendance opened (process {process_id}). Choose the class and subject, then start the camera session.", "success")
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        flash(f"Could not open Class Attendance: {exc}", "error")
    return redirect(url_for("index", date=request.form.get("date", date.today().isoformat())))


@app.route("/lecturers", methods=["GET", "POST"])
@hod_department_required
def lecturers_page(hod_department):
    if request.method == "POST":
        action = request.form.get("action", "create")
        now = datetime.now().isoformat(timespec="seconds")
        if action == "create":
            username = request.form.get("username", "").strip()
            display_name = request.form.get("display_name", "").strip()
            password = request.form.get("password", "")
            if not username or not display_name or len(username) > 80 or len(display_name) > 120:
                flash("Enter a valid username and full name.", "error")
            elif not password_meets_policy(password):
                flash("Password must be at least 6 characters and include uppercase and lowercase letters, a number, and a special character.", "error")
            else:
                try:
                    with db() as conn:
                        conn.execute("INSERT INTO users(username,password_hash,role,display_name,created_at) VALUES(?,?,?,?,?)",
                                     (username, generate_password_hash(password), "lecturer", display_name, now))
                    audit("lecturer_created", "user", username, display_name)
                    flash(f"Lecturer account '{username}' created.", "success")
                except sqlite3.IntegrityError:
                    flash("That username already exists.", "error")
        elif action == "assign":
            try:
                user_id = int(request.form.get("user_id", ""))
                class_id = int(request.form.get("class_id", ""))
                subject_text = request.form.get("subject_id", "").strip()
                subject_id = int(subject_text) if subject_text else None
                with db() as conn:
                    user = conn.execute("SELECT id,role FROM users WHERE id=?", (user_id,)).fetchone()
                    class_row = conn.execute("SELECT id FROM classes WHERE id=?", (class_id,)).fetchone()
                    subject = conn.execute("SELECT id,class_id FROM subjects WHERE id=?", (subject_id,)).fetchone() if subject_id else None
                    if not user or user["role"] != "lecturer" or not class_row:
                        raise ValueError("Choose a valid lecturer and class.")
                    if subject_id and (not subject or subject["class_id"] != class_id):
                        raise ValueError("The selected subject does not belong to that class.")
                    exists = conn.execute("SELECT id FROM lecturer_assignments WHERE user_id=? AND class_id=? AND COALESCE(subject_id,0)=COALESCE(?,0)",
                                           (user_id, class_id, subject_id)).fetchone()
                    if not exists:
                        conn.execute("INSERT INTO lecturer_assignments(user_id,class_id,subject_id,created_at) VALUES(?,?,?,?)",
                                     (user_id, class_id, subject_id, now))
                audit("lecturer_assigned", "class", class_id, f"user={user_id}; subject={subject_id}")
                flash("Lecturer assignment saved.", "success")
            except (ValueError, TypeError) as exc:
                flash(str(exc) or "Choose a valid assignment.", "error")
            except sqlite3.IntegrityError:
                flash("Could not save that assignment.", "error")
        return redirect(url_for("lecturers_page"))
    with db() as conn:
        lecturers = conn.execute("SELECT id,username,display_name,is_active,created_at FROM users WHERE role='lecturer' ORDER BY display_name").fetchall()
        classes = conn.execute("SELECT id,class_code,department,semester,section FROM classes ORDER BY department,semester,section").fetchall()
        subjects = conn.execute("SELECT id,class_id,code,name FROM subjects ORDER BY name").fetchall()
        assignments = conn.execute("""SELECT la.id,u.display_name,u.username,c.class_code,s.code AS subject_code,s.name AS subject_name
            FROM lecturer_assignments la JOIN users u ON u.id=la.user_id JOIN classes c ON c.id=la.class_id
            LEFT JOIN subjects s ON s.id=la.subject_id AND s.class_id=la.class_id ORDER BY u.display_name,c.class_code,s.name""").fetchall()
    return render_template("lecturers.html", lecturers=lecturers, classes=classes, subjects=subjects,
                           assignments=assignments, admin_user=session.get("username", "hod"))


@app.post("/lecturers/assignments/<int:assignment_id>/delete")
@hod_department_required
def delete_lecturer_assignment(assignment_id, hod_department):
    with db() as conn:
        row = conn.execute("SELECT user_id,class_id FROM lecturer_assignments WHERE id=?", (assignment_id,)).fetchone()
        conn.execute("DELETE FROM lecturer_assignments WHERE id=?", (assignment_id,))
    if row:
        audit("lecturer_assignment_revoked", "class", row["class_id"], f"user={row['user_id']}")
        flash("Lecturer assignment revoked.", "success")
    else:
        flash("Assignment not found.", "error")
    return redirect(url_for("lecturers_page"))


@app.route("/classes/<int:class_id>/subjects", methods=["GET", "POST"])
@hod_department_required
def class_subjects(class_id, hod_department):
    with db() as conn:
        # Verify the class belongs to HOD's department
        class_record = conn.execute("SELECT * FROM classes WHERE id=? AND (upper(department)=upper(?) OR upper(department)=upper(?))", (class_id, hod_department, hod_department)).fetchone()
        if not class_record:
            flash("Class not found or not in your assigned department.", "error")
            return redirect(url_for("department_management"))
        if request.method == "POST":
            code = request.form.get("code", "").strip().upper()
            name = request.form.get("name", "").strip()
            if not code or not name or len(code) > 30 or len(name) > 120:
                flash("Enter a subject code and name.", "error")
            else:
                try:
                    conn.execute("INSERT INTO subjects(class_id,code,name,created_at) VALUES(?,?,?,?)",
                                 (class_id, code, name, datetime.now().isoformat(timespec="seconds")))
                    flash("Subject added.", "success")
                except sqlite3.IntegrityError:
                    flash("That subject code already exists in this class.", "error")
            return redirect(url_for("class_subjects", class_id=class_id))
        subjects = conn.execute("SELECT * FROM subjects WHERE class_id=? ORDER BY code", (class_id,)).fetchall()
    return render_template("class_subjects.html", class_record=class_record, subjects=subjects,
                           admin_user=session.get("username", "hod"))


@app.post("/classes/<int:class_id>/subjects/<int:subject_id>/delete")
@role_required("hod")
def delete_subject(class_id, subject_id):
    try:
        with db() as conn:
            conn.execute("DELETE FROM subjects WHERE id=? AND class_id=?", (subject_id, class_id))
        flash("Subject deleted if it was not used by attendance history.", "success")
    except sqlite3.IntegrityError:
        flash("This subject has attendance history or timetable entries; remove those first.", "error")
    return redirect(url_for("class_subjects", class_id=class_id))


def parse_timetable_upload(file_storage):
    """Parse and validate a CSV/XLSX timetable without writing user files to disk."""
    filename = (file_storage.filename or "").lower()
    required = {"day", "subject_code", "subject", "start_time", "end_time", "section", "room"}
    if filename.endswith(".csv"):
        text = file_storage.stream.read().decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        rows = [{str(k).strip().lower(): v for k, v in row.items() if k is not None} for row in reader]
    elif filename.endswith(".xlsx"):
        try:
            import openpyxl
        except ImportError as exc:
            raise ValueError("Excel upload requires openpyxl: python -m pip install openpyxl") from exc
        workbook = openpyxl.load_workbook(file_storage, data_only=True, read_only=True)
        try:
            sheet = workbook.active
            values = list(sheet.iter_rows(values_only=True))
        finally:
            workbook.close()
        if not values:
            raise ValueError("The Excel file is empty.")
        headers = [str(v).strip().lower() if v is not None else "" for v in values[0]]
        rows = [{headers[i]: value for i, value in enumerate(vals) if i < len(headers) and headers[i]}
                for vals in values[1:] if any(v is not None for v in vals)]
    else:
        raise ValueError("Choose a .csv or .xlsx timetable file.")
    if not rows:
        raise ValueError("The timetable has no data rows.")
    errors, normalized = [], []
    valid_days = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
    def parse_time(value):
        if hasattr(value, "strftime"):
            return value.strftime("%H:%M")
        value = str(value).strip()
        for fmt in ("%H:%M", "%I:%M %p", "%I:%M%p"):
            try: return datetime.strptime(value, fmt).strftime("%H:%M")
            except ValueError: pass
        raise ValueError(f"Invalid time '{value}' (use HH:MM).")
    with db() as conn:
        classes = conn.execute("SELECT id,class_code,section,department FROM classes").fetchall()
        for number, row in enumerate(rows, 2):
            missing = required - set(row)
            if missing:
                errors.append(f"Row {number}: missing columns {', '.join(sorted(missing))}")
                continue
            try:
                day = str(row.get("day", "")).strip().lower()
                code = str(row.get("subject_code", "")).strip().upper()
                name = str(row.get("subject", "")).strip()
                section = str(row.get("section", "")).strip().casefold()
                room = str(row.get("room", "") or "").strip()
                if day not in valid_days: raise ValueError(f"Invalid day '{day}'.")
                if not code or not name: raise ValueError("Subject code and subject are required.")
                start, end = parse_time(row.get("start_time")), parse_time(row.get("end_time"))
                if end <= start: raise ValueError("End time must be after start time.")
                matches = [c for c in classes if section in {str(c['class_code']).casefold(), str(c['section']).casefold()}]
                if len(matches) != 1:
                    raise ValueError(f"Section '{row.get('section')}' must match exactly one class code or section value.")
                normalized.append({"class_id": matches[0]["id"], "class_code": matches[0]["class_code"],
                                   "day": day.title(), "code": code, "name": name,
                                   "start": start, "end": end, "room": room, "row": number})
            except (ValueError, TypeError) as exc:
                errors.append(f"Row {number}: {exc}")
    # Reject overlapping slots for the same class/day, even when subjects differ.
    for i, a in enumerate(normalized):
        for b in normalized[i+1:]:
            if a["class_id"] == b["class_id"] and a["day"] == b["day"]:
                if a["start"] < b["end"] and b["start"] < a["end"]:
                    errors.append(f"Rows {a['row']} and {b['row']}: overlapping timetable entries for {a['class_code']} on {a['day']}.")
    if errors:
        raise ValueError("\n".join(errors))
    return normalized


@app.route("/timetable", methods=["GET", "POST"])
@hod_department_required
def timetable_page(hod_department):
    department_id_text = request.values.get("department_id", "").strip()
    department = None
    with db() as conn:
        if department_id_text:
            try:
                department_id = int(department_id_text)
            except ValueError:
                flash("Invalid department.", "error")
                return redirect(url_for("index"))
            department = conn.execute("SELECT * FROM departments WHERE id=?", (department_id,)).fetchone()
            if not department:
                flash("Department not found.", "error")
                return redirect(url_for("index"))
            # Verify department matches HOD's assigned department
            if department["code"].strip().casefold() != hod_department.strip().casefold() and department["name"].strip().casefold() != hod_department.strip().casefold():
                flash("You can only manage your assigned department.", "error")
                return redirect(url_for("index"))
        else:
            # Default to HOD's assigned department
            department = conn.execute("SELECT * FROM departments WHERE upper(code)=upper(?) OR upper(name)=upper(?)", (hod_department, hod_department)).fetchone()

    if request.method == "POST":
        if not department:
            flash("Open a department workspace before importing a timetable.", "error")
            return redirect(url_for("department_management"))
        upload = request.files.get("timetable_file")
        if not upload or not upload.filename:
            flash("Choose a CSV or XLSX timetable file.", "error")
        else:
            try:
                rows = parse_timetable_upload(upload)
                if department:
                    with db() as conn:
                        department_class_ids = {row[0] for row in conn.execute(
                            "SELECT id FROM classes WHERE upper(department)=upper(?) OR upper(department)=upper(?)",
                            (department["code"], department["name"])).fetchall()}
                    if any(row["class_id"] not in department_class_ids for row in rows):
                        raise ValueError(f"This timetable contains classes outside {department['name']}.")
                now = datetime.now().isoformat(timespec="seconds")
                with db() as conn:
                    # A valid upload replaces only the selected department's timetable atomically.
                    conn.execute("""DELETE FROM timetable_entries WHERE class_id IN
                        (SELECT id FROM classes WHERE upper(department)=upper(?) OR upper(department)=upper(?))""",
                                 (department["code"], department["name"]))
                    for row in rows:
                        subject = conn.execute("SELECT id FROM subjects WHERE class_id=? AND upper(code)=upper(?)",
                                               (row["class_id"], row["code"])).fetchone()
                        if subject:
                            subject_id = subject["id"]
                            conn.execute("UPDATE subjects SET name=? WHERE id=?", (row["name"], subject_id))
                        else:
                            subject_id = conn.execute("INSERT INTO subjects(class_id,code,name,created_at) VALUES(?,?,?,?)",
                                                      (row["class_id"], row["code"], row["name"], now)).lastrowid
                        conn.execute("INSERT INTO timetable_entries(class_id,subject_id,day_of_week,start_time,end_time,room,created_at) VALUES(?,?,?,?,?,?,?)",
                                     (row["class_id"], subject_id, row["day"], row["start"], row["end"], row["room"], now))
                audit("timetable_imported", "timetable", str(department["id"]), f"{len(rows)} entries")
                flash(f"Imported {len(rows)} timetable entries. Automatic launch runs while app.py is running on the camera computer.", "success")
            except (ValueError, sqlite3.Error) as exc:
                flash(f"Timetable import failed: {exc}", "error")
        return redirect(url_for("timetable_page", department_id=department["id"] if department else None))
    with db() as conn:
        if department:
            entries = conn.execute("""SELECT t.*,c.class_code,s.code AS subject_code,s.name AS subject_name
                FROM timetable_entries t JOIN classes c ON c.id=t.class_id JOIN subjects s ON s.id=t.subject_id AND s.class_id=t.class_id
                WHERE upper(c.department)=upper(?) OR upper(c.department)=upper(?)
                ORDER BY CASE t.day_of_week WHEN 'Monday' THEN 1 WHEN 'Tuesday' THEN 2 WHEN 'Wednesday' THEN 3 WHEN 'Thursday' THEN 4 WHEN 'Friday' THEN 5 WHEN 'Saturday' THEN 6 ELSE 7 END,t.start_time,c.class_code""",
                (department["code"], department["name"])).fetchall()
        else:
            entries = conn.execute("""SELECT t.*,c.class_code,s.code AS subject_code,s.name AS subject_name
                FROM timetable_entries t JOIN classes c ON c.id=t.class_id JOIN subjects s ON s.id=t.subject_id AND s.class_id=t.class_id
                ORDER BY CASE t.day_of_week WHEN 'Monday' THEN 1 WHEN 'Tuesday' THEN 2 WHEN 'Wednesday' THEN 3 WHEN 'Thursday' THEN 4 WHEN 'Friday' THEN 5 WHEN 'Saturday' THEN 6 ELSE 7 END,t.start_time,c.class_code""").fetchall()
    return render_template("timetable.html", entries=entries, department=department,
                           admin_user=session.get("username", "hod"))


@app.get("/classes/<int:class_id>/timetable")
@class_access_required
def class_timetable(class_id):
    with db() as conn:
        class_record = conn.execute("SELECT * FROM classes WHERE id=?", (class_id,)).fetchone()
        entries = conn.execute("""SELECT t.*,s.code AS subject_code,s.name AS subject_name FROM timetable_entries t
            JOIN subjects s ON s.id=t.subject_id AND s.class_id=t.class_id WHERE t.class_id=? ORDER BY CASE t.day_of_week WHEN 'Monday' THEN 1 WHEN 'Tuesday' THEN 2 WHEN 'Wednesday' THEN 3 WHEN 'Thursday' THEN 4 WHEN 'Friday' THEN 5 WHEN 'Saturday' THEN 6 ELSE 7 END,t.start_time""", (class_id,)).fetchall()
        if session.get("role") == "lecturer":
            all_subjects = conn.execute("SELECT 1 FROM lecturer_assignments WHERE user_id=? AND class_id=? AND subject_id IS NULL", (session["user_id"], class_id)).fetchone()
            if not all_subjects:
                allowed = {r[0] for r in conn.execute("SELECT subject_id FROM lecturer_assignments WHERE user_id=? AND class_id=? AND subject_id IS NOT NULL", (session["user_id"], class_id))}
                entries = [e for e in entries if e["subject_id"] in allowed]
    return render_template("class_timetable.html", class_record=class_record, entries=entries,
                           admin_user=session.get("username", "lecturer"))


def create_attendance_session(class_id, subject_id, session_date, start_time, end_time, source_timetable_id=None):
    now = datetime.now().isoformat(timespec="seconds")
    with db() as conn:
        subject = conn.execute("SELECT id FROM subjects WHERE id=? AND class_id=?", (subject_id, class_id)).fetchone()
        if not subject:
            raise ValueError("Choose a subject that belongs to this class.")
        if source_timetable_id is not None:
            timetable_entry = conn.execute(
                "SELECT id FROM timetable_entries WHERE id=? AND class_id=? AND subject_id=?",
                (source_timetable_id, class_id, subject_id),
            ).fetchone()
            if not timetable_entry:
                raise ValueError("The timetable entry does not belong to this class and subject.")
            existing = conn.execute("SELECT id FROM attendance_sessions WHERE source_timetable_id=? AND session_date=?",
                                    (source_timetable_id, session_date)).fetchone()
            if existing:
                return existing["id"], False
        # Also prevent a re-imported timetable (new entry ID) from duplicating the same class/subject slot.
        existing_slot = conn.execute("SELECT id FROM attendance_sessions WHERE class_id=? AND subject_id=? AND session_date=? AND start_time=?",
                                     (class_id, subject_id, session_date, start_time)).fetchone()
        if existing_slot:
            return existing_slot["id"], False
        cur = conn.execute("""INSERT INTO attendance_sessions(class_id,subject_id,session_date,start_time,end_time,status,source_timetable_id,created_at)
            VALUES(?,?,?,?,?,'scheduled',?,?)""", (class_id, subject_id, session_date, start_time, end_time, source_timetable_id, now))
        return cur.lastrowid, True


def launch_class_attendance(session_id, class_id):
    script = BASE_DIR / "class_attendance_web.py"
    if not script.is_file():
        raise FileNotFoundError("class_attendance_web.py is missing from the project folder.")
    process_id, _log_path = launch_desktop_script(
        script, "--session-id", session_id, "--class-id", class_id,
        startup_wait=3.0, session_id=session_id,
    )
    return process_id


@app.route("/classes/<int:class_id>/attendance", methods=["GET"])
@class_access_required
def class_attendance_page(class_id):
    with db() as conn:
        class_record = conn.execute("SELECT * FROM classes WHERE id=?", (class_id,)).fetchone()
        subjects = conn.execute("SELECT * FROM subjects WHERE class_id=? ORDER BY code", (class_id,)).fetchall()
    if not class_record:
        flash("Class not found.", "error")
        return redirect(url_for("lecturer_dashboard" if session.get("role") == "lecturer" else "department_management"))
    if session.get("role") == "lecturer":
        with db() as conn:
            class_wide = conn.execute("SELECT 1 FROM lecturer_assignments WHERE user_id=? AND class_id=? AND subject_id IS NULL", (session["user_id"], class_id)).fetchone()
            allowed_subjects = {r[0] for r in conn.execute("SELECT subject_id FROM lecturer_assignments WHERE user_id=? AND class_id=? AND subject_id IS NOT NULL", (session["user_id"], class_id))}
        if not class_wide:
            subjects = [s for s in subjects if s["id"] in allowed_subjects]
    selected_date = request.args.get("date", "").strip()
    if selected_date:
        try:
            date.fromisoformat(selected_date)
        except ValueError:
            selected_date = ""
    date_from = request.args.get("from", "").strip()
    date_to = request.args.get("to", "").strip()
    for key, value in (("from", date_from), ("to", date_to)):
        if value:
            try:
                date.fromisoformat(value)
            except ValueError:
                if key == "from":
                    date_from = ""
                else:
                    date_to = ""
    selected_day = request.args.get("day", "").strip().title()
    valid_days = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    if selected_day not in valid_days:
        selected_day = ""
    selected_subject = request.args.get("subject", "").strip()
    try:
        selected_subject_id = int(selected_subject) if selected_subject else None
    except ValueError:
        selected_subject_id = None
    if selected_subject_id not in {s["id"] for s in subjects}:
        selected_subject_id = None
    selected_subject = str(selected_subject_id) if selected_subject_id else ""

    session_filters = ["a.class_id=?"]
    session_params = [class_id]
    if selected_date:
        session_filters.append("a.session_date=?")
        session_params.append(selected_date)
    if date_from:
        session_filters.append("a.session_date>=?")
        session_params.append(date_from)
    if date_to:
        session_filters.append("a.session_date<=?")
        session_params.append(date_to)
    if selected_day:
        session_filters.append("strftime('%w',a.session_date)=?")
        session_params.append(str((valid_days.index(selected_day) + 1) % 7))
    if selected_subject_id:
        session_filters.append("a.subject_id=?")
        session_params.append(selected_subject_id)
    session_where = " AND ".join(session_filters)

    with db() as conn:
        sessions = conn.execute(f"""SELECT a.*,strftime('%w',a.session_date) AS weekday_number,s.code AS subject_code,s.name AS subject_name,
            (SELECT COUNT(*) FROM attendance_records r WHERE r.session_id=a.id AND r.status IN ('Present','Late')) AS present_count
            FROM attendance_sessions a JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id WHERE {session_where}
            ORDER BY a.session_date DESC,a.start_time DESC LIMIT 500""", session_params).fetchall()
        if session.get("role") == "lecturer":
            class_wide = conn.execute("SELECT 1 FROM lecturer_assignments WHERE user_id=? AND class_id=? AND subject_id IS NULL", (session["user_id"], class_id)).fetchone()
            if not class_wide:
                sessions = [r for r in sessions if r["subject_id"] in allowed_subjects]
    # Build subject-wise attendance history (aggregate across all sessions per subject)
    students = load_students()
    subject_history = []
    with db() as conn:
        for subj in subjects:
            # Get all completed sessions for this subject in this class
            history_filters = ["a.class_id=?", "a.subject_id=?", "a.status='completed'"]
            history_params = [class_id, subj["id"]]
            if selected_date:
                history_filters.append("a.session_date=?")
                history_params.append(selected_date)
            if date_from:
                history_filters.append("a.session_date>=?")
                history_params.append(date_from)
            if date_to:
                history_filters.append("a.session_date<=?")
                history_params.append(date_to)
            if selected_day:
                history_filters.append("strftime('%w',a.session_date)=?")
                history_params.append(str((valid_days.index(selected_day) + 1) % 7))
            if selected_subject_id and selected_subject_id != subj["id"]:
                continue
            subj_sessions = conn.execute(f"""SELECT a.id FROM attendance_sessions a
                WHERE {' AND '.join(history_filters)} ORDER BY a.session_date DESC""",
                history_params).fetchall()
            if not subj_sessions:
                continue
            session_ids = [s["id"] for s in subj_sessions]
            placeholders = ",".join("?" * len(session_ids))
            # Get all records across these sessions
            records = conn.execute(f"""SELECT roll, status, marked_at FROM attendance_records
                WHERE session_id IN ({placeholders})""", session_ids).fetchall()
            # Group by student roll
            student_records = {}
            for rec in records:
                student_records.setdefault(rec["roll"], []).append(rec)
            # Get assigned students for this class
            assigned_rolls = [r[0] for r in conn.execute("SELECT roll FROM class_students WHERE class_id=? ORDER BY roll", (class_id,))]
            present_rows = []
            absent_rows = []
            for roll in assigned_rolls:
                student = students.get(roll, {"name": "Unknown"})
                recs = student_records.get(roll, [])
                # Student is present if marked Present/Late in any session
                is_present = any(r["status"] in ("Present", "Late") for r in recs)
                # Latest marked time
                latest_time = max((r["marked_at"] for r in recs), default="—")
                if is_present:
                    present_rows.append({"roll": roll, "name": student["name"], "sessions": len(recs), "last_marked": latest_time})
                else:
                    status = recs[0]["status"] if recs else "Absent"
                    absent_rows.append({"roll": roll, "name": student["name"], "status": status, "sessions": len(recs)})
            subject_history.append({
                "subject": subj,
                "total_sessions": len(subj_sessions),
                "present_rows": present_rows,
                "absent_rows": absent_rows,
            })
    return render_template("class_attendance.html", class_record=class_record, subjects=subjects, sessions=sessions,
                           subject_history=subject_history,
                           selected_date=selected_date, date_from=date_from, date_to=date_to, selected_day=selected_day,
                           selected_subject=selected_subject,
                           admin_user=session.get("username", "user"), load_students=load_students)


@app.route("/classes/<int:class_id>/attendance/start-mode", methods=["POST"])
@class_access_required
def start_attendance_mode(class_id):
    mode = request.form.get("mode")
    now = datetime.now()
    session_id = None
    try:
        allowed_subject_ids = lecturer_subject_scope(class_id)
        if mode == "scheduled":
            # Find the active timetable entry for today/now, with fallback to the next upcoming slot
            current_day = now.strftime("%A")
            current_time = now.strftime("%H:%M")
            with db() as conn:
                subject_sql, subject_params = subject_scope_clause("t.subject_id", allowed_subject_ids)
                timetable = conn.execute(
                    """SELECT t.id, t.subject_id, t.start_time, t.end_time FROM timetable_entries t
                    WHERE t.class_id=? AND t.day_of_week=? AND t.start_time<=? AND t.end_time>=?""" + subject_sql,
                    (class_id, current_day, current_time, current_time, *subject_params)
                ).fetchone()
                if not timetable:
                    # Fallback: find the next upcoming session today
                    timetable = conn.execute(
                        """SELECT t.id, t.subject_id, t.start_time, t.end_time FROM timetable_entries t
                        WHERE t.class_id=? AND t.day_of_week=? AND t.start_time>?""" + subject_sql + " " +
                        """ORDER BY t.start_time ASC LIMIT 1""",
                        (class_id, current_day, current_time, *subject_params)
                    ).fetchone()
                    if timetable:
                        flash("Starting the next upcoming scheduled session.", "info")
                    else:
                        flash("No scheduled session found for today.", "error")
                        return redirect(url_for("class_attendance_page", class_id=class_id))
                # Create/find session linked to the timetable entry
                session_id, _ = create_attendance_session(
                    class_id,
                    timetable["subject_id"],
                    now.date().isoformat(),
                    timetable["start_time"],
                    timetable["end_time"],
                    timetable["id"]
                )
        else:
            # Manual session
            subject_id = int(request.form.get("subject_id", ""))
            if allowed_subject_ids is not None and subject_id not in allowed_subject_ids:
                raise ValueError("You can start attendance only for your assigned subjects.")
            start = now.strftime("%H:%M")
            end = (now + timedelta(minutes=60)).strftime("%H:%M")
            session_id, _ = create_attendance_session(class_id, subject_id, now.date().isoformat(), start, end)

        with db() as conn:
            conn.execute("UPDATE attendance_sessions SET status='running',started_at=?,started_by_user_id=?,launch_attempts=launch_attempts+1 WHERE id=? AND status IN ('scheduled','running','failed')",
                         (now.isoformat(timespec="seconds"), session.get("user_id"), session_id))

        pid = launch_class_attendance(session_id, class_id)
        flash(f"Attendance camera launched (Session #{session_id}).", "success")

    except Exception as exc:
        if session_id:
            with db() as conn:
                conn.execute("UPDATE attendance_sessions SET status='failed',process_id=NULL WHERE id=? AND status='running'", (session_id,))
        flash(f"Could not start attendance: {exc}", "error")

    return redirect(url_for("class_attendance_page", class_id=class_id))


@app.get("/classes/<int:class_id>/sessions/<int:session_id>")
@class_access_required
def class_session_report(class_id, session_id):
    students = load_students()
    with db() as conn:
        session_row = conn.execute("""SELECT a.*,c.class_code,s.code AS subject_code,s.name AS subject_name
            FROM attendance_sessions a JOIN classes c ON c.id=a.class_id JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id
            WHERE a.id=? AND a.class_id=?""", (session_id, class_id)).fetchone()
        if not session_row:
            flash("Session not found.", "error")
            return redirect(url_for("class_attendance_page", class_id=class_id))

        if session.get("role") == "lecturer":
            allowed = conn.execute("SELECT 1 FROM lecturer_assignments WHERE user_id=? AND class_id=? AND (subject_id IS NULL OR subject_id=?) LIMIT 1",
                                   (session["user_id"], class_id, session_row["subject_id"])).fetchone()
            if not allowed:
                return render_template("forbidden.html"), 403

        assigned_rolls = [r[0] for r in conn.execute("SELECT roll FROM class_students WHERE class_id=? ORDER BY roll", (class_id,))]
        records = {r["roll"]: r for r in conn.execute("SELECT * FROM attendance_records WHERE session_id=?", (session_id,))}

        roster_rows = []

        for roll in assigned_rolls:
            student = students.get(roll, {"name": "Unknown"})
            record = records.get(roll)
            is_present = bool(record and record["status"] in ("Present", "Late"))
            row_data = {
                "roll": roll,
                "name": student["name"],
                "status": "Present" if is_present else "Absent",
                "time": record["marked_at"] if is_present else "—"
            }
            roster_rows.append(row_data)

    return render_template("class_session_report.html",
                           session_row=session_row,
                           roster_rows=roster_rows,
                           admin_user=session.get("username", "user"))


@app.get("/classes/<int:class_id>/sessions/<int:session_id>/export.csv")
@class_access_required
def export_class_session_csv(class_id, session_id):
    with db() as conn:
        session_row = conn.execute("""SELECT a.*,c.class_code,s.code AS subject_code,s.name AS subject_name
            FROM attendance_sessions a JOIN classes c ON c.id=a.class_id JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id
            WHERE a.id=? AND a.class_id=?""", (session_id, class_id)).fetchone()
        if not session_row:
            flash("Session not found.", "error")
            return redirect(url_for("class_attendance_page", class_id=class_id))
        if session.get("role") == "lecturer":
            allowed = conn.execute("SELECT 1 FROM lecturer_assignments WHERE user_id=? AND class_id=? AND (subject_id IS NULL OR subject_id=?) LIMIT 1",
                                   (session["user_id"], class_id, session_row["subject_id"])).fetchone()
            if not allowed:
                return render_template("forbidden.html"), 403
        assigned = [r[0] for r in conn.execute("SELECT roll FROM class_students WHERE class_id=? ORDER BY roll", (class_id,))]
        records = {r["roll"]: r for r in conn.execute("SELECT roll,status,marked_at FROM attendance_records WHERE session_id=?", (session_id,))}
    students = load_students()
    headers = ["Class", "Subject Code", "Subject Name", "Session Date", "Start Time", "End Time",
               "Roll Number", "Student Name", "Status", "Marked At"]
    rows = []
    for roll in assigned:
        student = students.get(roll, {"name": "Unknown"})
        record = records.get(roll)
        rows.append([session_row["class_code"], session_row["subject_code"], session_row["subject_name"],
                     session_row["session_date"], session_row["start_time"], session_row["end_time"], roll,
                     student["name"], record["status"] if record else "Absent / not marked", record["marked_at"] if record else ""])
    filename = f"attendance_{session_row['class_code']}_{session_row['session_date']}_session-{session_id}.csv"
    return _csv_download(headers, rows, filename)


@app.get("/classes/<int:class_id>/sessions/<int:session_id>/export.xlsx")
@class_access_required
def export_class_session_excel(class_id, session_id):
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        flash("Excel export needs openpyxl.", "error")
        return redirect(url_for("class_session_report", class_id=class_id, session_id=session_id))
    allowed_subject_ids = lecturer_subject_scope(class_id)
    with db() as conn:
        session_row = conn.execute("""SELECT a.*,c.class_code,s.code AS subject_code,s.name AS subject_name
            FROM attendance_sessions a JOIN classes c ON c.id=a.class_id JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id
            WHERE a.id=? AND a.class_id=?""", (session_id, class_id)).fetchone()
        if not session_row:
            flash("Session not found.", "error")
            return redirect(url_for("class_attendance_page", class_id=class_id))
        if allowed_subject_ids is not None and session_row["subject_id"] not in allowed_subject_ids:
            return render_template("forbidden.html"), 403
        assigned = [r[0] for r in conn.execute("SELECT roll FROM class_students WHERE class_id=? ORDER BY roll", (class_id,))]
        records = {r["roll"]: r for r in conn.execute("SELECT roll,status,marked_at FROM attendance_records WHERE session_id=?", (session_id,))}
    students = load_students()
    headers = ["Class", "Subject Code", "Subject Name", "Session Date", "Start Time", "End Time",
               "Roll Number", "Student Name", "Status", "Marked At"]
    rows = []
    for roll in assigned:
        student = students.get(roll, {"name": "Unknown"})
        record = records.get(roll)
        rows.append([session_row["class_code"], session_row["subject_code"], session_row["subject_name"],
                     session_row["session_date"], session_row["start_time"], session_row["end_time"], roll,
                     student["name"], record["status"] if record else "Absent / not marked", record["marked_at"] if record else ""])
    filename = f"attendance_{session_row['class_code']}_{session_row['session_date']}_session-{session_id}.xlsx"
    return _excel_download(headers, rows, "Attendance", filename)


@app.get("/classes/<int:class_id>/sessions/<int:session_id>/export.pdf")
@class_access_required
def export_class_session_pdf(class_id, session_id):
    try:
        import reportlab  # noqa: F401
    except ImportError:
        flash("PDF export needs reportlab.", "error")
        return redirect(url_for("class_session_report", class_id=class_id, session_id=session_id))
    allowed_subject_ids = lecturer_subject_scope(class_id)
    with db() as conn:
        session_row = conn.execute("""SELECT a.*,c.class_code,s.code AS subject_code,s.name AS subject_name
            FROM attendance_sessions a JOIN classes c ON c.id=a.class_id JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id
            WHERE a.id=? AND a.class_id=?""", (session_id, class_id)).fetchone()
        if not session_row:
            flash("Session not found.", "error")
            return redirect(url_for("class_attendance_page", class_id=class_id))
        if allowed_subject_ids is not None and session_row["subject_id"] not in allowed_subject_ids:
            return render_template("forbidden.html"), 403
        assigned = [r[0] for r in conn.execute("SELECT roll FROM class_students WHERE class_id=? ORDER BY roll", (class_id,))]
        records = {r["roll"]: r for r in conn.execute("SELECT roll,status,marked_at FROM attendance_records WHERE session_id=?", (session_id,))}
    students = load_students()
    headers = ["Class", "Subject Code", "Subject Name", "Session Date", "Start Time", "End Time",
               "Roll Number", "Student Name", "Status", "Marked At"]
    rows = []
    for roll in assigned:
        student = students.get(roll, {"name": "Unknown"})
        record = records.get(roll)
        rows.append([session_row["class_code"], session_row["subject_code"], session_row["subject_name"],
                     session_row["session_date"], session_row["start_time"], session_row["end_time"], roll,
                     student["name"], record["status"] if record else "Absent / not marked", record["marked_at"] if record else ""])
    filename = f"attendance_{session_row['class_code']}_{session_row['session_date']}_session-{session_id}.pdf"
    return _pdf_download(f"Attendance Report: {session_row['class_code']} - {session_row['subject_name']}",
                         f"Date: {session_row['session_date']} | Time: {session_row['start_time']}–{session_row['end_time']}",
                         headers, rows, filename)


@app.get("/classes/<int:class_id>/export.csv")
@class_access_required
def export_class_csv(class_id):
    allowed_subject_ids = lecturer_subject_scope(class_id)
    scope_sql, scope_params = subject_scope_clause("a.subject_id", allowed_subject_ids)
    date_sql, date_params, start_date, end_date = attendance_date_filter("a.session_date")
    with db() as conn:
        class_record = conn.execute("SELECT * FROM classes WHERE id=?", (class_id,)).fetchone()
        if not class_record:
            flash("Class not found.", "error")
            return redirect(url_for("department_management"))
        assigned = [r[0] for r in conn.execute("SELECT roll FROM class_students WHERE class_id=? ORDER BY roll", (class_id,))]
        sessions = conn.execute("""SELECT a.*, s.code AS subject_code, s.name AS subject_name
            FROM attendance_sessions a JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id
            WHERE a.class_id=? AND a.status='completed'""" + date_sql + scope_sql +
            " ORDER BY a.session_date DESC, a.start_time DESC", (class_id, *date_params, *scope_params)).fetchall()

        # Collect all attendance records
        session_ids = [s["id"] for s in sessions]
        records = {}
        if session_ids:
            placeholders = ",".join("?" * len(session_ids))
            recs = conn.execute(f"SELECT session_id, roll, status, marked_at FROM attendance_records WHERE session_id IN ({placeholders})", session_ids).fetchall()
            for r in recs:
                records[(r["session_id"], r["roll"])] = r

    students = load_students()
    headers = ["Class", "Subject Code", "Subject Name", "Session Date", "Time", "Roll Number",
               "Student Name", "Status", "Marked At"]
    rows = []

    for s_row in sessions:
        for roll in assigned:
            student = students.get(roll, {"name": "Unknown"})
            rec = records.get((s_row["id"], roll))
            rows.append([
                class_record["class_code"],
                s_row["subject_code"],
                s_row["subject_name"],
                s_row["session_date"],
                f"{s_row['start_time']}–{s_row['end_time']}",
                roll,
                student["name"],
                rec["status"] if rec else "Absent / not marked",
                rec["marked_at"] if rec else ""
            ])

    filename = f"class_attendance_{class_record['class_code']}_summary{_date_range_filename(start_date, end_date)}.csv"
    return _csv_download(headers, rows, filename)


@app.get("/classes/<int:class_id>/export.xlsx")
@class_access_required
def export_class_excel(class_id):
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        flash("Excel export needs openpyxl.", "error")
        return redirect(url_for("class_dashboard", class_id=class_id))
    allowed_subject_ids = lecturer_subject_scope(class_id)
    scope_sql, scope_params = subject_scope_clause("a.subject_id", allowed_subject_ids)
    date_sql, date_params, start_date, end_date = attendance_date_filter("a.session_date")
    with db() as conn:
        class_record = conn.execute("SELECT * FROM classes WHERE id=?", (class_id,)).fetchone()
        if not class_record:
            flash("Class not found.", "error")
            return redirect(url_for("department_management"))
        assigned = [r[0] for r in conn.execute("SELECT roll FROM class_students WHERE class_id=? ORDER BY roll", (class_id,))]
        sessions = conn.execute("""SELECT a.*, s.code AS subject_code, s.name AS subject_name
            FROM attendance_sessions a JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id
            WHERE a.class_id=? AND a.status='completed'""" + date_sql + scope_sql +
            " ORDER BY a.session_date DESC, a.start_time DESC", (class_id, *date_params, *scope_params)).fetchall()

        session_ids = [s["id"] for s in sessions]
        records = {}
        if session_ids:
            placeholders = ",".join("?" * len(session_ids))
            recs = conn.execute(f"SELECT session_id, roll, status, marked_at FROM attendance_records WHERE session_id IN ({placeholders})", session_ids).fetchall()
            for r in recs:
                records[(r["session_id"], r["roll"])] = r

    students = load_students()
    headers = ["Class", "Subject Code", "Subject Name", "Session Date", "Time", "Roll Number",
               "Student Name", "Status", "Marked At"]
    rows = []

    for s_row in sessions:
        for roll in assigned:
            student = students.get(roll, {"name": "Unknown"})
            rec = records.get((s_row["id"], roll))
            rows.append([
                class_record["class_code"],
                s_row["subject_code"],
                s_row["subject_name"],
                s_row["session_date"],
                f"{s_row['start_time']}–{s_row['end_time']}",
                roll,
                student["name"],
                rec["status"] if rec else "Absent / not marked",
                rec["marked_at"] if rec else ""
            ])

    filename = f"class_attendance_{class_record['class_code']}_summary{_date_range_filename(start_date, end_date)}.xlsx"
    return _excel_download(headers, rows, "Class Attendance", filename)


@app.get("/classes/<int:class_id>/export.pdf")
@class_access_required
def export_class_pdf(class_id):
    try:
        import reportlab  # noqa: F401
    except ImportError:
        flash("PDF export needs reportlab.", "error")
        return redirect(url_for("class_dashboard", class_id=class_id))
    allowed_subject_ids = lecturer_subject_scope(class_id)
    scope_sql, scope_params = subject_scope_clause("a.subject_id", allowed_subject_ids)
    date_sql, date_params, start_date, end_date = attendance_date_filter("a.session_date")
    with db() as conn:
        class_record = conn.execute("SELECT * FROM classes WHERE id=?", (class_id,)).fetchone()
        if not class_record:
            flash("Class not found.", "error")
            return redirect(url_for("department_management"))
        assigned = [r[0] for r in conn.execute("SELECT roll FROM class_students WHERE class_id=? ORDER BY roll", (class_id,))]
        sessions = conn.execute("""SELECT a.*, s.code AS subject_code, s.name AS subject_name
            FROM attendance_sessions a JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id
            WHERE a.class_id=? AND a.status='completed'""" + date_sql + scope_sql +
            " ORDER BY a.session_date DESC, a.start_time DESC", (class_id, *date_params, *scope_params)).fetchall()

        session_ids = [s["id"] for s in sessions]
        records = {}
        if session_ids:
            placeholders = ",".join("?" * len(session_ids))
            recs = conn.execute(f"SELECT session_id, roll, status, marked_at FROM attendance_records WHERE session_id IN ({placeholders})", session_ids).fetchall()
            for r in recs:
                records[(r["session_id"], r["roll"])] = r

    students = load_students()
    headers = ["Class", "Subject Code", "Subject Name", "Session Date", "Time", "Roll Number",
               "Student Name", "Status", "Marked At"]
    rows = []
    for s_row in sessions:
        for roll in assigned:
            student = students.get(roll, {"name": "Unknown"})
            rec = records.get((s_row["id"], roll))
            rows.append([
                class_record["class_code"],
                s_row["subject_code"],
                s_row["subject_name"],
                s_row["session_date"],
                f"{s_row['start_time']}–{s_row['end_time']}",
                roll,
                student["name"],
                rec["status"] if rec else "Absent / not marked",
                rec["marked_at"] if rec else ""
            ])

    filename = f"class_attendance_{class_record['class_code']}_summary{_date_range_filename(start_date, end_date)}.pdf"
    return _pdf_download(f"Class Attendance Summary: {class_record['class_code']}",
                         f"Date range: {_date_range_label(start_date, end_date)} | Completed sessions: {len(sessions)} | Students in class: {len(assigned)}",
                         headers, rows, filename)



def recover_stale_sessions(now):
    """Fail sessions that have been 'running' far past their scheduled window.

    Checks both process liveness and heartbeat to detect hung processes.
    Any session whose start time predates the end of its scheduled window
    plus the grace period plus a buffer is considered unrecoverable and
    reset so the scheduler can relaunch it.
    """
    try:
        with db() as conn:
            rows = conn.execute("""SELECT id, started_at, heartbeat_at, session_date, end_time, process_id
                FROM attendance_sessions WHERE status='running' AND started_at IS NOT NULL""").fetchall()
        for row in rows:
            try:
                started = datetime.fromisoformat(row["started_at"])
            except (ValueError, TypeError):
                continue
            try:
                end_dt = datetime.strptime(f"{row['session_date']} {row['end_time']}", "%Y-%m-%d %H:%M")
            except (ValueError, TypeError):
                continue
            deadline = end_dt + timedelta(minutes=GRACE_MINUTES + STALE_SESSION_BUFFER_MINUTES)
            if now <= deadline:
                continue

            # Check process and heartbeat
            process_alive = False
            if row["process_id"]:
                try:
                    process_alive = psutil.Process(int(row["process_id"])).is_running()
                except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, TypeError):
                    process_alive = False

            heartbeat_recent = False
            if row["heartbeat_at"]:
                try:
                    hb = datetime.fromisoformat(row["heartbeat_at"])
                    heartbeat_recent = (now - hb).total_seconds() < 30
                except (ValueError, TypeError):
                    pass

            if process_alive and heartbeat_recent:
                continue

            with db() as conn:
                conn.execute("UPDATE attendance_sessions SET status='failed', process_id=NULL WHERE id=?",
                             (row["id"],))
            audit("attendance_session_stale", "session", row["id"],
                  f"running since {row['started_at']} past deadline {deadline.isoformat(timespec='seconds')}; process_alive={process_alive}, heartbeat_recent={heartbeat_recent}")
            notify_lecturers_of_stale_session(row["id"])
    except sqlite3.Error:
        pass


def notify_lecturers_of_stale_session(session_id):
    """Log notification for stale session recovery."""
    try:
        with db() as conn:
            session_row = conn.execute("""SELECT a.*, c.class_code, s.name AS subject_name,
                u.display_name FROM attendance_sessions a
                JOIN classes c ON c.id=a.class_id
                JOIN subjects s ON s.id=a.subject_id AND s.class_id=a.class_id
                LEFT JOIN users u ON u.id=a.started_by_user_id
                WHERE a.id=?""", (session_id,)).fetchone()
            if session_row:
                audit("stale_session_notification", "session", session_id,
                      f"Auto-recovered stale session for {session_row['class_code']} / {session_row['subject_name']} (was started by {session_row['display_name'] or 'unknown'})")
    except sqlite3.Error:
        pass


def scheduler_tick(now=None):
    """Launch scheduled sessions once per timetable entry/date; start within grace window or if currently ongoing."""
    now = now or datetime.now()
    recover_stale_sessions(now)
    day_name = now.strftime("%A")
    current = now.strftime("%H:%M")
    # Catch-up window: classes that started within GRACE_MINUTES
    lower_catchup = (now - timedelta(minutes=GRACE_MINUTES)).strftime("%H:%M")
    # Also catch currently ongoing classes: start_time <= now AND end_time >= now
    with db() as conn:
        entries = conn.execute("""SELECT t.*,s.name AS subject_name FROM timetable_entries t
            JOIN subjects s ON s.id=t.subject_id AND s.class_id=t.class_id WHERE t.is_active=1 AND t.day_of_week=?
            AND (
                (t.start_time <= ? AND t.start_time >= ?)  -- catch-up: started in last GRACE_MINUTES
                OR (t.start_time <= ? AND t.end_time >= ?) -- ongoing: class is in session right now
            )""",
            (day_name, current, lower_catchup, current, current)).fetchall()
    for entry in entries:
        session_id = None
        try:
            session_id, created = create_attendance_session(entry["class_id"], entry["subject_id"], now.date().isoformat(),
                                                            entry["start_time"], entry["end_time"], entry["id"])
            with db() as conn:
                existing = conn.execute("SELECT status,process_id,launch_attempts FROM attendance_sessions WHERE id=?", (session_id,)).fetchone()
            if not created and existing:
                if existing["status"] in ("completed",):
                    continue
                if existing["status"] == "running" and existing["process_id"]:
                    try:
                        if psutil.Process(int(existing["process_id"])).is_running():
                            continue  # the previous camera process is still alive
                    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, TypeError):
                        pass  # stale process record; safe to recover the existing session
                if existing["launch_attempts"] >= 2:
                    continue
            with db() as conn:
                conn.execute("""UPDATE attendance_sessions SET status='running',started_at=COALESCE(started_at,?),
                    launch_attempts=launch_attempts+1 WHERE id=?""", (now.isoformat(timespec="seconds"), session_id))
            pid = launch_class_attendance(session_id, entry["class_id"])
            audit("attendance_auto_started", "session", session_id, f"timetable={entry['id']}")
        except Exception as exc:
            if session_id:
                with db() as conn:
                    conn.execute("UPDATE attendance_sessions SET status='failed',process_id=NULL WHERE id=?", (session_id,))
            print(f"[scheduler] Could not launch timetable entry {entry['id']}: {exc}")

    process_parent_notifications()


def process_parent_notifications():
    """Notify guardians once after a completed timetable attendance session."""
    from parent_notifications import configured_channel, send_absence_alert

    channel = configured_channel()
    if not channel:
        return
    with db() as conn:
        sessions = conn.execute("""SELECT a.id,a.class_id,a.session_date,c.class_code,s.name AS subject_name
            FROM attendance_sessions a
            JOIN classes c ON c.id=a.class_id
            JOIN subjects s ON s.id=a.subject_id
            WHERE a.status='completed' AND a.source_timetable_id IS NOT NULL
            ORDER BY a.completed_at,a.id""").fetchall()
    student_names = load_students()
    for sess in sessions:
        with db() as conn:
            students = conn.execute("""SELECT cs.roll,sc.parent_mobile
                FROM class_students cs
                LEFT JOIN student_contacts sc ON sc.roll=cs.roll
                LEFT JOIN attendance_records ar ON ar.session_id=? AND ar.roll=cs.roll
                    AND ar.status IN ('Present','Late')
                WHERE cs.class_id=? AND ar.roll IS NULL""", (sess['id'], sess['class_id'])).fetchall()
            for student in students:
                conn.execute("""INSERT OR IGNORE INTO parent_message_log
                    (session_id,roll,channel,status,created_at,updated_at)
                    VALUES(?,?,?,'pending',?,?)""",
                    (sess['id'], student['roll'], channel, datetime.now().isoformat(timespec='seconds'),
                     datetime.now().isoformat(timespec='seconds')))
        for student in students:
            with db() as conn:
                log_row = conn.execute("SELECT status FROM parent_message_log WHERE session_id=? AND roll=?",
                                       (sess['id'], student['roll'])).fetchone()
            if not log_row or log_row['status'] != 'pending':
                continue
            phone = (student['parent_mobile'] or '').strip()
            if not phone:
                status, provider_sid, error = 'skipped', '', 'No parent mobile number on file.'
            else:
                name = student_names.get(student['roll'], {}).get('name', student['roll'])
                try:
                    provider_sid = send_absence_alert(channel, phone, name, sess['class_code'],
                                                      sess['subject_name'], sess['session_date'])
                    status, error = 'sent', ''
                except Exception as exc:
                    status, provider_sid, error = 'failed', '', str(exc)[:500]
                    print(f"[notifications] Could not notify roll {student['roll']} for session {sess['id']}: {exc}")
            with db() as conn:
                conn.execute("""UPDATE parent_message_log SET channel=?,status=?,provider_sid=?,error=?,updated_at=?
                    WHERE session_id=? AND roll=? AND status='pending'""",
                    (channel, status, provider_sid, error, datetime.now().isoformat(timespec='seconds'),
                     sess['id'], student['roll']))


def scheduler_loop():
    import time
    print("[scheduler] Timetable scheduler active; automatic attendance starts when a scheduled slot is reached (30-minute catch-up window).")
    while True:
        try:
            scheduler_tick()
        except Exception as exc:
            print(f"[scheduler] {exc}")
        time.sleep(15)


@app.get("/health")
def health():
    """Comprehensive system health check for monitoring and debugging."""
    from constants import SCHEDULER_INTERVAL_SECONDS
    import threading
    from camera_utils import quick_camera_check

    checks = {}
    overall = "healthy"

    # 1. Database connectivity
    try:
        with db() as conn:
            conn.execute("SELECT 1")
        checks["database"] = {"status": "ok", "message": "Connected"}
    except Exception as e:
        checks["database"] = {"status": "error", "message": str(e)}
        overall = "degraded"

    # 2. ONNX model files
    models_dir = BASE_DIR / "models"
    camera_program = BASE_DIR / "class_attendance_web.py"
    checks["attendance_program"] = {
        "status": "ok" if camera_program.is_file() else "error",
        "message": "Camera attendance program present" if camera_program.is_file()
        else "class_attendance_web.py is missing",
    }
    if not camera_program.is_file():
        overall = "degraded"
    required_models = [
        "face_detection_yunet_2023mar.onnx",
        "face_recognition_sface_2021dec.onnx",
    ]
    missing = [m for m in required_models if not (models_dir / m).exists()]
    if missing:
        checks["models"] = {"status": "error", "message": f"Missing: {', '.join(missing)}"}
        overall = "degraded"
    else:
        checks["models"] = {"status": "ok", "message": "All ONNX models present"}

    # 3. Face Landmarker model
    landmarker_path = models_dir / "face_landmarker.task"
    if landmarker_path.exists():
        checks["landmarker"] = {"status": "ok", "message": "Face landmarker model present"}
    else:
        checks["landmarker"] = {"status": "error", "message": "face_landmarker.task missing"}
        overall = "degraded"

    # 4. Camera availability
    try:
        import cv2
        camera_ok, camera_msg = quick_camera_check(cv2)
        checks["camera"] = {"status": "ok" if camera_ok else "error", "message": camera_msg}
        if not camera_ok:
            overall = "degraded"
    except Exception as e:
        checks["camera"] = {"status": "error", "message": f"Check failed: {e}"}
        overall = "degraded"

    # 5. Scheduler thread status
    scheduler_thread = next((t for t in threading.enumerate() if t.name == "attendance-scheduler"), None)
    if scheduler_thread and scheduler_thread.is_alive():
        checks["scheduler"] = {"status": "ok", "message": "Scheduler thread running"}
    else:
        checks["scheduler"] = {"status": "error", "message": "Scheduler thread not found"}
        overall = "degraded"

    # 6. Active sessions count
    try:
        with db() as conn:
            running = conn.execute("SELECT COUNT(*) FROM attendance_sessions WHERE status='running'").fetchone()[0]
            scheduled = conn.execute("SELECT COUNT(*) FROM attendance_sessions WHERE status='scheduled' AND session_date=?", (date.today().isoformat(),)).fetchone()[0]
        checks["sessions"] = {"status": "ok", "message": f"Running: {running}, Scheduled today: {scheduled}"}
    except Exception as e:
        checks["sessions"] = {"status": "error", "message": str(e)}
        overall = "degraded"

    return jsonify({
        "status": overall,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "checks": checks
    })


init_db()
if __name__ == "__main__":
    with db() as conn:
        has_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] > 0
    print("Smart Attendance Dashboard: http://127.0.0.1:5000")
    if not has_users:
        print("First run: open http://127.0.0.1:5000/setup to create the Principal account.")
    import threading
    threading.Thread(target=scheduler_loop, name="attendance-scheduler", daemon=True).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
