# Smart Attendance System — Complete System Design Document

**Version:** 2.0  
**Date:** 2026-12-05  
**Status:** Production-Ready Design Specification

---

## 1. Executive Summary

Smart Attendance is a production-grade, Flask-based attendance management system designed for educational institutions. It implements a three-tier role hierarchy (Principal → HOD → Lecturer) with department-scoped isolation, real-time face recognition (YuNet/SFace ONNX models), dual persistence (SQLite + CSV), and automated background scheduling.

**Key Differentiators:**
- Zero external dependencies for face recognition (runs on CPU via ONNX Runtime)
- Department-level data isolation enforced at the database and decorator layers
- Dual-database architecture separating authentication from legacy attendance data
- Comprehensive audit logging and security hardening (CSRF, timing-safe compares, password policies)

---

## 2. Architecture Overview

### 2.1 High-Level Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           SMART ATTENDANCE SYSTEM                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────┐  │
│  │   Browser    │◄───│  Flask App   │◄───│  APScheduler │    │  Models/ │  │
│  │  (Jinja2)    │    │  (app.py)    │    │  (Background)│    │ YuNet/   │  │
│  └──────────────┘    └──────┬───────┘    └──────────────┘    │ SFace    │  │
│                             │                                 │ (ONNX)   │  │
│              ┌──────────────┼──────────────┐                  └──────────┘  │
│              │              │              │                                │
│       ┌──────▼──────┐ ┌─────▼─────┐ ┌──────▼──────┐                        │
│       │ dashboard_  │ │ smart_    │ │  CSV Files  │                        │
│       │ admin.db    │ │attendance.│ │ (Attendance)│                        │
│       │ (Auth,      │ │   db      │ │             │                        │
│       │  Classes,   │ │ (Legacy   │ │  /attendance│                        │
│       │  Depart-    │ │  Student  │ │  _records/  │                        │
│       │  ments)     │ │  Data)    │ │             │                        │
│       └─────────────┘ └───────────┘ └─────────────┘                        │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Technology Stack

| Layer | Technology | Version | Rationale |
|-------|------------|---------|-----------|
| Web Framework | Flask | 3.x | Lightweight, explicit routing, Jinja2 native |
| Database | SQLite 3 | Built-in | Zero-config, WAL mode for concurrency, FK support |
| ORM | Raw SQL (sqlite3) | Stdlib | No abstraction overhead, full control over schema |
| Face Detection | YuNet | ONNX | CPU-optimized, 300+ FPS on modern CPUs |
| Face Recognition | SFace | ONNX | 512-dim embeddings, cosine similarity |
| Inference Runtime | ONNX Runtime | 1.18+ | Cross-platform, no GPU required |
| Scheduler | APScheduler | 3.10+ | Background jobs, cron-like triggers |
| Templating | Jinja2 | 3.x | Flask-native, auto-escaping |
| Password Hashing | Werkzeug (pbkdf2:sha256) | Stdlib | Industry standard, configurable rounds |
| CSRF Protection | HMAC (HMAC-SHA256) | Stdlib | Timing-safe comparison, per-session tokens |

### 2.3 Directory Structure

```
smart_attendance/
├── app.py                      # Main application (179KB, single-file monolith)
├── constants.py                # Configuration constants
├── data_paths.py               # Path resolution for databases/files
├── migrate_users.py            # One-time migration script
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── static/
│   └── style.css               # Clean, professional styling (no frameworks)
├── templates/
│   ├── base layouts (23 templates)
│   ├── login.html              # Principal login
│   ├── hod_login.html          # HOD login
│   ├── lecturer_login.html     # Lecturer login
│   ├── reset_password.html     # Role-aware password reset
│   ├── principal_dashboard.html
│   ├── department_dashboard.html
│   ├── class_dashboard.html
│   ├── class_attendance.html
│   ├── class_students.html
│   ├── class_subjects.html
│   ├── class_timetable.html
│   ├── class_session_report.html
│   ├── class_management.html
│   ├── departments.html
│   ├── students.html
│   ├── lecturers.html
│   ├── timetable.html
│   ├── setup.html
│   ├── student_report.html
│   └── forbidden.html
├── attendance_records/         # CSV exports (auto-created)
├── dashboard_admin.db          # Primary DB (auth, classes, departments)
└── smart_attendance.db         # Legacy DB (student face data, old attendance)
```

---

## 3. Data Model

### 3.1 Entity Relationship Diagram

```
┌─────────────┐       ┌─────────────┐       ┌─────────────┐
│ departments │       │    users    │       │   classes   │
├─────────────┤       ├─────────────┤       ├─────────────┤
│ id (PK)     │◄──────│ id (PK)     │◄──────│ id (PK)     │
│ code        │       │ username    │       │ class_code  │
│ name        │       │ password_hsh│       │ department  │
│ hod_user_id │──────►│ role        │       │ semester    │
│ created_at  │       │ is_active   │       │ section     │
└─────────────┘       │ department  │       │ academic_yr │
                      │ display_name│       │ created_at  │
                      │ created_at  │       └──────┬──────┘
                      └──────┬──────┘              │
                             │                     │
              ┌──────────────┼──────────────┐      │
              ▼              ▼              ▼      ▼
        ┌──────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐
        │ subjects │ │ timetable  │ │attendance_ │ │  students  │
        ├──────────┤ ├────────────┤ │ sessions   │ │ (legacy DB)│
        │ id (PK)  │ │ id (PK)    │ ├────────────┤ ├────────────┤
        │ class_id │ │ class_id   │ │ id (PK)    │ │ id (PK)    │
        │ code     │ │ subject_id │ │ class_id   │ │ roll       │
        │ name     │ │ day        │ │ subject_id │ │ name       │
        │ lecturer │ │ start_time │ │ session_dt │ │ branch     │
        └──────────┘ │ end_time   │ │ status     │ │ face_embd  │
                     │ room       │ │ created_by │ │ created_at │
                     └────────────┘ └────────────┘ └────────────┘
                              │
                              ▼
                     ┌────────────────┐
                     │ attendance_    │
                     │ records        │
                     ├────────────────┤
                     │ id (PK)        │
                     │ session_id     │
                     │ student_id     │
                     │ status         │
                     │ marked_at      │
                     │ method         │
                     └────────────────┘
```

### 3.2 Schema Definitions (dashboard_admin.db)

```sql
-- Core authentication & authorization
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('principal','hod','lecturer')),
    is_active INTEGER DEFAULT 1,
    department TEXT,
    display_name TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX idx_users_role ON users(role);
CREATE INDEX idx_users_department ON users(department);

-- Department hierarchy
CREATE TABLE departments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    hod_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TEXT DEFAULT (datetime('now'))
);

-- Class management (department-scoped)
CREATE TABLE classes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_code TEXT NOT NULL,
    department TEXT NOT NULL,
    semester TEXT,
    section TEXT,
    academic_year TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(class_code, department, academic_year)
);

CREATE INDEX idx_classes_department ON classes(department);

-- Subject assignments (HOD manages)
CREATE TABLE subjects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    code TEXT NOT NULL,
    name TEXT NOT NULL,
    lecturer_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    UNIQUE(class_id, code)
);

CREATE INDEX idx_subjects_class ON subjects(class_id);
CREATE INDEX idx_subjects_lecturer ON subjects(lecturer_id);

-- Timetable (weekly recurring)
CREATE TABLE timetable (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    subject_id INTEGER NOT NULL REFERENCES subjects(id) ON DELETE CASCADE,
    day TEXT NOT NULL CHECK (day IN ('Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday')),
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    room TEXT
);

CREATE INDEX idx_timetable_class_day ON timetable(class_id, day);

-- Attendance sessions (one per class+subject+datetime)
CREATE TABLE attendance_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    subject_id INTEGER NOT NULL REFERENCES subjects(id) ON DELETE CASCADE,
    session_date TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    status TEXT DEFAULT 'scheduled' CHECK (status IN ('scheduled','running','completed','cancelled')),
    weekday_number INTEGER,
    created_by INTEGER REFERENCES users(id),
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX idx_sessions_class_date ON attendance_sessions(class_id, session_date);
CREATE INDEX idx_sessions_subject ON attendance_sessions(subject_id);

-- Individual attendance records
CREATE TABLE attendance_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES attendance_sessions(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('present','absent','late','excused')),
    marked_at TEXT DEFAULT (datetime('now')),
    method TEXT DEFAULT 'face'
);

CREATE UNIQUE INDEX idx_attendance_unique ON attendance_records(session_id, student_id);
CREATE INDEX idx_attendance_session ON attendance_records(session_id);

-- Audit trail (append-only)
CREATE TABLE audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT DEFAULT (datetime('now')),
    actor TEXT,
    action TEXT,
    entity_type TEXT,
    entity_id TEXT,
    details TEXT
);

CREATE INDEX idx_audit_timestamp ON audit_log(timestamp);
CREATE INDEX idx_audit_actor ON audit_log(actor);

-- Access log (security monitoring)
CREATE TABLE access_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT DEFAULT (datetime('now')),
    username TEXT,
    role TEXT,
    endpoint TEXT,
    method TEXT,
    ip TEXT,
    success INTEGER
);

CREATE INDEX idx_access_timestamp ON access_log(timestamp);
CREATE INDEX idx_access_username ON access_log(username);
```

### 3.3 Legacy Database (smart_attendance.db)

```sql
-- Student face enrollment data (from Tkinter Student Manager)
CREATE TABLE students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    roll TEXT NOT NULL,
    name TEXT NOT NULL,
    branch TEXT NOT NULL,          -- Maps to department.code
    face_embedding BLOB,           -- 512-dim float32 array (SFace)
    face_image BLOB,               -- Reference photo
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX idx_students_branch ON students(branch);
CREATE INDEX idx_students_roll ON students(roll, branch);

-- Legacy attendance (CSV-compatible)
CREATE TABLE attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    roll TEXT NOT NULL,
    name TEXT NOT NULL,
    branch TEXT NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    subject TEXT NOT NULL,
    status TEXT DEFAULT 'present'
);
```

---

## 4. Role-Based Access Control (RBAC)

### 4.1 Role Hierarchy

```
┌─────────────────────┐
│      PRINCIPAL      │  ← Global access, all departments
│   (Super Admin)     │
└─────────┬───────────┘
          │ manages
          ▼
┌─────────────────────┐
│        HOD          │  ← Department-scoped (single department)
│  (Dept Head)        │
└─────────┬───────────┘
          │ manages
          ▼
┌─────────────────────┐
│      LECTURER       │  ← Class/Subject-scoped (assigned only)
│  (Faculty)          │
└─────────────────────┘
```

### 4.2 Permission Matrix

| Action | Principal | HOD | Lecturer |
|--------|-----------|-----|----------|
| Create departments | ✅ | ❌ | ❌ |
| Assign HOD to department | ✅ | ❌ | ❌ |
| Create classes | ✅ | Own dept only | ❌ |
| Manage subjects | ✅ | Own dept only | ❌ |
| Assign lecturers to subjects | ✅ | Own dept only | ❌ |
| Import timetable | ✅ | Own dept only | ❌ |
| View all students | ✅ | Own dept only | Assigned classes only |
| Start attendance session | ✅ | Own dept classes | Assigned subjects only |
| View attendance reports | ✅ | Own dept classes | Assigned subjects only |
| Export data (CSV/Excel/PDF) | ✅ | Own dept | Assigned classes |
| Manage lecturer accounts | ✅ | Own dept only | ❌ |
| Reset passwords (any role) | Self + All | Self + Dept users | Request (HOD verifies) |
| View audit/access logs | ✅ | Own dept only | ❌ |

### 4.3 Decorator Implementation

```python
# app.py - Lines 278-402

def role_required(*allowed_roles):
    """Enforce role at route level."""
    def decorator(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            if not session.get('user_id') or session.get('role') not in allowed_roles:
                flash("Unauthorized access.", "error")
                return redirect(url_for('login'))
            return f(*args, **kwargs)
        return wrapped
    return decorator

def hod_department_required(f):
    """Ensure HOD only accesses their assigned department."""
    @wraps(f)
    def wrapped(*args, **kwargs):
        if session.get('role') != 'hod':
            return f(*args, **kwargs)
        dept_id = kwargs.get('department_id')
        if not dept_id:
            return f(*args, **kwargs)
        with db() as conn:
            dept = conn.execute("SELECT hod_user_id FROM departments WHERE id=?", (dept_id,)).fetchone()
            if not dept or dept['hod_user_id'] != session['user_id']:
                flash("Access denied: not your department.", "error")
                return redirect(url_for('hod_dashboard'))
        return f(*args, **kwargs)
    return wrapped

def class_access_required(f):
    """Ensure lecturer only accesses assigned classes."""
    @wraps(f)
    def wrapped(*args, **kwargs):
        if session.get('role') != 'lecturer':
            return f(*args, **kwargs)
        class_id = kwargs.get('class_id')
        if not class_id:
            return f(*args, **kwargs)
        with db() as conn:
            allowed = conn.execute("""
                SELECT 1 FROM subjects WHERE class_id=? AND lecturer_id=?
            """, (class_id, session['user_id'])).fetchone()
            if not allowed:
                flash("Access denied: not assigned to this class.", "error")
                return redirect(url_for('lecturer_dashboard'))
        return f(*args, **kwargs)
    return wrapped
```

---

## 5. Authentication & Security

### 5.1 Login Flow

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  /login     │────►│  Validate   │────►│  Set Session│
│  (Principal)│     │  Credentials│     │  + Redirect │
└─────────────┘     └─────────────┘     └─────────────┘
       │                   │                   │
       │                   │                   ▼
       │                   │            ┌─────────────┐
       │                   │            │ /principal  │
       │                   │            │ (Dashboard) │
       │                   │            └─────────────┘
       ▼                   ▼
┌─────────────┐     ┌─────────────┐
│ /hod-login  │     │ /lecturer-  │
│             │     │ login       │
└─────────────┘     └─────────────┘
       │                   │
       └───────────────────┘
              │
              ▼
      ┌─────────────┐
      │ Role Check  │
      │ + Dept/Class│
      │ Validation  │
      └─────────────┘
              │
              ▼
      ┌─────────────┐
      │ Role-Specific│
      │ Dashboard   │
      └─────────────┘
```

### 5.2 Password Policy

```python
# constants.py / app.py
PASSWORD_POLICY = {
    "min_length": 6,
    "require_uppercase": True,
    "require_lowercase": True,
    "require_digit": True,
    "require_special": True
}

SPECIAL_CHARS = set("!@#$%^&*()_+-=[]{}|;:,.<>?")
```

### 5.3 CSRF Protection

```python
# Per-session token, HMAC-SHA256 with timing-safe comparison
def generate_csrf_token():
    if 'csrf_token' not in session:
        session['csrf_token'] = secrets.token_hex(32)
    return session['csrf_token']

def validate_csrf_token(token):
    expected = session.get('csrf_token')
    return expected and hmac.compare_digest(expected, token)
```

### 5.4 Password Reset Flow (Three Variants)

```
PRINCIPAL RESET (Self-Service)
─────────────────────────────────
1. GET /reset-password?role=principal
2. POST: target_username + verifying_username (self) + current_password + new_password
3. Validates: target=verifier AND current_password correct
4. Updates hash, audits, redirects to /login

HOD RESET (Authority-Based)
─────────────────────────────────
1. GET /reset-password?role=hod
2. POST: target_username (any user) + verifying_username (HOD self) + HOD current_password + new_password
3. Validates: verifier is active HOD AND password correct
4. Updates ANY user's hash, audits with HOD name, redirects to target's login

LECTURER RESET (Request-Based)
─────────────────────────────────
1. GET /reset-password?role=lecturer
2. POST: target_username (self) + verifying_username (HOD) + HOD current_password + new_password
3. Validates: verifier is active HOD AND password correct
4. Updates lecturer's hash, audits with HOD name, redirects to /lecturer-login
```

---

## 6. Face Recognition Pipeline

### 6.1 Model Specifications

| Model | Task | Input | Output | Format |
|-------|------|-------|--------|--------|
| YuNet | Face Detection | 320×320 BGR | Bboxes + 5 landmarks | ONNX |
| SFace | Face Recognition | 112×112 Aligned | 512-dim embedding (L2 norm) | ONNX |

### 6.2 Recognition Flow

```
┌─────────────┐
│  Camera     │
│  Frame      │
└──────┬──────┘
       ▼
┌─────────────┐     ┌──────────────────┐
│  YuNet      │────►│  Bounding Boxes  │
│  Detect     │     │  + Landmarks     │
└─────────────┘     └────────┬─────────┘
                             │
                    ┌────────▼────────┐
                    │  Align & Crop   │  (112×112, affine warp using landmarks)
                    │  (5 landmarks)  │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │  SFace          │
                    │  Embedding      │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │  Cosine Sim     │  threshold: 0.363 (configurable)
                    │  vs Enrolled    │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │  Match / No     │
                    │  Match          │
                    └─────────────────┘
```

### 6.3 Class-Scoped Recognition

```python
# Only students enrolled in the specific class are considered
def get_class_students(class_id):
    with db() as conn:
        # Join classes → department → students (legacy DB) by branch code
        dept_code = conn.execute(
            "SELECT department FROM classes WHERE id=?", (class_id,)
        ).fetchone()['department']
    
    with legacy_db() as conn:
        return conn.execute(
            "SELECT id, roll, name, face_embedding FROM students WHERE branch=?",
            (dept_code,)
        ).fetchall()
```

---

## 7. Attendance Session Management

### 7.1 Session Lifecycle

```
SCHEDULED ──► RUNNING ──► COMPLETED
                │           │
                │           ├──► Face Recognition marks students
                │           ├──► Auto-marks absentees after grace period
                │           └──► CSV + SQLite + Audit log
                │
                └──► CANCELLED (manual or timeout)
```

### 7.2 Automatic Scheduler (APScheduler)

```python
# Background job runs every minute
scheduler.add_job(
    func=check_and_launch_sessions,
    trigger='interval',
    minutes=1,
    id='attendance_scheduler'
)

def check_and_launch_sessions():
    now = datetime.now()
    today = now.strftime('%A')
    current_time = now.strftime('%H:%M')
    
    with db() as conn:
        # Find timetable entries matching now
        slots = conn.execute("""
            SELECT t.*, c.id as class_id, c.class_code, s.code as subject_code, s.name as subject_name
            FROM timetable t
            JOIN classes c ON c.id = t.class_id
            JOIN subjects s ON s.id = t.subject_id
            WHERE t.day = ? AND t.start_time <= ? AND t.end_time > ?
              AND EXISTS (SELECT 1 FROM attendance_sessions 
                          WHERE class_id=c.id AND subject_id=s.id AND session_date=date('now')
                          AND status IN ('scheduled','running'))
        """, (today, current_time, current_time)).fetchall()
        
        for slot in slots:
            launch_session(slot)
```

### 7.3 Grace Period & Late Marking

```python
GRACE_MINUTES = 10  # constants.py

def mark_attendance(session_id, student_id, method='face'):
    session = get_session(session_id)
    start = datetime.strptime(f"{session['session_date']} {session['start_time']}", '%Y-%m-%d %H:%M')
    now = datetime.now()
    diff = (now - start).total_seconds() / 60
    
    if diff <= GRACE_MINUTES:
        status = 'present'
    elif diff <= GRACE_MINUTES + 20:
        status = 'late'
    else:
        status = 'absent'  # or don't mark
    
    # Insert with upsert (one record per student per session)
    conn.execute("""
        INSERT OR REPLACE INTO attendance_records (session_id, student_id, status, method)
        VALUES (?, ?, ?, ?)
    """, (session_id, student_id, status, method))
```

---

## 8. Dual Database Architecture

### 8.1 Separation of Concerns

| Database | Purpose | Tables | Access Pattern |
|----------|---------|--------|----------------|
| `dashboard_admin.db` | Authentication, Authorization, Class Management, Attendance Sessions, Audit | users, departments, classes, subjects, timetable, attendance_sessions, attendance_records, audit_log, access_log | Primary (all web requests) |
| `smart_attendance.db` | Student Face Enrollment, Legacy Attendance | students, attendance | Read-only (face embeddings), Legacy compatibility |

### 8.2 Data Synchronization

```python
# When HOD creates a class, students are linked by department code
def get_students_for_class(class_id):
    with db() as conn:
        dept = conn.execute("SELECT department FROM classes WHERE id=?", (class_id,)).fetchone()
    
    # Legacy DB uses branch code = department code
    with legacy_db() as conn:
        return conn.execute("""
            SELECT id, roll, name, face_embedding 
            FROM students WHERE branch=?
        """, (dept['department'],)).fetchall()
```

### 8.3 Connection Management

```python
# app.py - Lines 80-95
@contextmanager
def db():
    """Primary database with WAL mode, FK enforcement, busy timeout."""
    conn = sqlite3.connect(DASHBOARD_DB, timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

@contextmanager
def legacy_db():
    """Legacy student/attendance database."""
    conn = sqlite3.connect(LEGACY_ATTENDANCE_DB, timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()
```

---

## 9. Export & Reporting

### 9.1 Supported Formats

| Format | Implementation | Use Case |
|--------|----------------|----------|
| CSV | Python `csv` module | Raw data, spreadsheet import |
| Excel | `openpyxl` | Formatted reports, styling |
| PDF | `fpdf2` | Official records, printing |

### 9.2 Export Endpoints

```
/export/class/<class_id>/csv?start_date=...&end_date=...
/export/class/<class_id>/excel?start_date=...&end_date=...
/export/class/<class_id>/pdf?start_date=...&end_date=...

/export/session/<session_id>/csv
/export/session/<session_id>/excel
/export/session/<session_id>/pdf

/export/department/<dept_id>/csv
/export/student/<student_id>/pdf  (individual report)
```

### 9.3 Report Structure

**Class Session Report:**
- Session metadata (date, time, subject, class)
- Present students table (roll, name, mark time, method)
- Absent students table (roll, name)
- Summary statistics
- Export buttons

**Student Individual Report:**
- Student info (roll, name, class, department)
- Attendance by subject (sessions attended / total / percentage)
- Chronological session history
- Overall percentage

---

## 10. UI/UX Design System

### 10.1 Design Principles

- **No external CSS frameworks** — Pure CSS with CSS custom properties
- **Semantic HTML** — Accessible by default
- **Consistent spacing scale** — 4px base unit (0.25rem)
- **Monochrome + single accent** — Professional, printable
- **Responsive** — Mobile sidebar collapse, fluid tables

### 10.2 CSS Custom Properties (style.css)

```css
:root {
    /* Colors */
    --bg: #fafafa;
    --surface: #ffffff;
    --border: #e5e5e5;
    --text: #1a1a1a;
    --text-muted: #666666;
    --primary: #1f6feb;
    --primary-hover: #1558b8;
    --danger: #cf222e;
    --success: #1a7f37;
    --warning: #9a6700;
    
    /* Spacing */
    --space-1: 0.25rem;  --space-2: 0.5rem;
    --space-3: 0.75rem;  --space-4: 1rem;
    --space-5: 1.5rem;   --space-6: 2rem;
    
    /* Typography */
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, monospace;
    --text-sm: 0.875rem; --text-base: 1rem; --text-lg: 1.125rem;
    
    /* Layout */
    --sidebar-width: 240px;
    --header-height: 56px;
    --radius: 6px;
    --shadow: 0 1px 3px rgba(0,0,0,0.08);
    --transition: 150ms ease;
}
```

### 10.3 Component Library

| Component | Class | Usage |
|-----------|-------|-------|
| Layout | `.layout`, `.sidebar`, `.main` | App shell |
| Topbar | `.topbar`, `.eyebrow`, `.button` | Page header |
| Panel | `.panel`, `.panel-head`, `.table-wrap` | Content sections |
| Tables | `.table-wrap table`, `.status`, `.status-pill` | Data display |
| Forms | `.field`, `.button.primary`, `.button.ghost` | Inputs |
| Cards | `.class-module-card`, `.stat-card` | Dashboards |
| Flash | `.flash.error`, `.flash.success` | Notifications |

---

## 11. API Endpoints Reference

### 11.1 Authentication

| Method | Endpoint | Role | Description |
|--------|----------|------|-------------|
| GET/POST | `/login` | Public | Principal sign in |
| GET/POST | `/hod-login` | Public | HOD sign in |
| GET/POST | `/lecturer-login` | Public | Lecturer sign in |
| POST | `/logout` | All | Clear session |
| GET/POST | `/reset-password` | Public | Role-aware password reset |
| GET/POST | `/setup` | Public | Initial Principal creation |

### 11.2 Principal Routes

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/principal` | Global dashboard |
| GET | `/departments` | Department management |
| POST | `/departments` | Create department |
| POST | `/departments/<id>/assign-hod` | Assign HOD user |
| GET | `/departments/<id>` | Department workspace (redirect) |
| GET | `/students` | All students (filterable) |
| GET | `/lecturers` | All lecturers |
| POST | `/lecturers` | Create lecturer account |
| GET | `/audit-log` | System audit trail |
| GET | `/access-log` | Security access log |

### 11.3 HOD Routes

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/hod-dashboard` | HOD landing page |
| GET | `/departments/<id>` | Department workspace |
| GET | `/departments/<id>/classes` | Class management |
| POST | `/departments/<id>/classes` | Create class |
| GET | `/departments/<id>/classes/<class_id>` | Class workspace |
| GET | `/students?branch=<code>` | Department students |
| GET | `/lecturers` | Department lecturers |
| POST | `/lecturers` | Create lecturer (dept-scoped) |
| GET | `/timetable/<dept_id>` | Timetable import/view |

### 11.4 Class Workspace Routes (Shared)

| Method | Endpoint | Roles | Description |
|--------|----------|-------|-------------|
| GET | `/class/<id>` | HOD, Lecturer | Class dashboard |
| GET | `/class/<id>/students` | HOD, Lecturer | Student roster |
| GET | `/class/<id>/subjects` | HOD | Subject management |
| POST | `/class/<id>/subjects` | HOD | Create subject |
| POST | `/subjects/<id>/assign` | HOD | Assign lecturer |
| GET | `/class/<id>/timetable` | HOD, Lecturer | Weekly timetable |
| POST | `/class/<id>/timetable/import` | HOD | CSV import |
| GET | `/class/<id>/attendance` | HOD, Lecturer | Attendance page |
| POST | `/class/<id>/attendance/start` | HOD, Lecturer | Launch session |
| GET | `/class/<id>/session/<sid>/report` | HOD, Lecturer | Session report |
| GET | `/export/class/<id>/csv\|excel\|pdf` | HOD, Lecturer | Class exports |

---

## 12. Deployment & Operations

### 12.1 Requirements

```
Python 3.10+
Flask 3.x
APScheduler 3.10+
ONNX Runtime 1.18+
openpyxl 3.1+
fpdf2 2.7+
```

### 12.2 Model Files (Required)

Place in `models/` directory:
- `face_detection_yunet_2023mar.onnx` (~2.5 MB)
- `face_recognition_sface_2021dec.onnx` (~6.5 MB)

Download from OpenCV Zoo or provided distribution.

### 12.3 Environment Variables

```bash
# Optional - defaults shown
SECRET_KEY=your-super-secret-key-change-in-production
DATABASE_PATH=dashboard_admin.db
LEGACY_DB_PATH=smart_attendance.db
MODELS_DIR=models
ATTENDANCE_RECORDS_DIR=attendance_records
GRACE_MINUTES=10
RECOGNITION_THRESHOLD=0.363
SESSION_DURATION_MINUTES=50
```

### 12.4 Running

```bash
# Development
python app.py

# Production (with gunicorn)
gunicorn -w 4 -b 0.0.0.0:5000 app:app

# With systemd (Linux)
# [Unit]
# Description=Smart Attendance
# After=network.target
#
# [Service]
# Type=simple
# User=attendance
# WorkingDirectory=/opt/smart_attendance
# ExecStart=/opt/smart_attendance/venv/bin/gunicorn -w 4 -b 0.0.0.0:5000 app:app
# Restart=on-failure
#
# [Install]
# WantedBy=multi-user.target
```

### 12.5 Backup Strategy

```bash
# Daily backup (cron)
0 2 * * * sqlite3 /path/dashboard_admin.db ".backup /backups/dashboard_admin_$(date +\%F).db"
0 2 * * * sqlite3 /path/smart_attendance.db ".backup /backups/smart_attendance_$(date +\%F).db"
0 3 * * * tar -czf /backups/attendance_records_$(date +\%F).tar.gz /path/attendance_records/
```

---

## 13. Testing Checklist

### 13.1 Authentication

- [ ] Principal login → dashboard
- [ ] HOD login → department workspace
- [ ] Lecturer login → assigned classes only
- [ ] Cross-role access denied (HOD can't access other dept)
- [ ] Lecturer can't access unassigned class
- [ ] CSRF token validation on all POST forms
- [ ] Session expiry handling

### 13.2 Password Reset

- [ ] Principal self-reset (current password)
- [ ] HOD resets any user (HOD credentials)
- [ ] Lecturer requests reset (HOD verifies)
- [ ] Invalid credentials rejected
- [ ] Password policy enforced on new password
- [ ] Audit log entry created

### 13.3 Attendance

- [ ] Manual session start (HOD/Lecturer)
- [ ] Scheduled session auto-launch (scheduler)
- [ ] Face recognition marks present
- [ ] Grace period → present, late, absent logic
- [ ] One mark per student per session (unique constraint)
- [ ] CSV/Excel/PDF export all work
- [ ] Absent students auto-marked after session ends

### 13.4 Data Integrity

- [ ] Foreign keys enforced (ON DELETE CASCADE/SET NULL)
- [ ] Unique constraints prevent duplicates
- [ ] WAL mode handles concurrent readers
- [ ] Audit log captures all mutations
- [ ] Access log captures all requests

---

## 14. Future Extensibility

### 14.1 Planned Enhancements

| Feature | Effort | Dependencies |
|---------|--------|--------------|
| Multi-factor authentication (TOTP) | Medium | pyotp |
| Email notifications (session start, absentees) | Medium | SMTP config |
| Student mobile app (QR check-in fallback) | High | React Native / Flutter |
| Analytics dashboard (trends, heatmaps) | Medium | Chart.js |
| REST API for external integrations | Medium | Flask-RESTful |
| Docker containerization | Low | Dockerfile |
| PostgreSQL migration path | Medium | SQLAlchemy |

### 14.2 Scalability Considerations

- **Current**: Single-server, SQLite, CPU inference
- **Next**: Read replicas for reporting, Redis for session cache
- **Future**: PostgreSQL + pgvector for embedding search, GPU inference workers

---

## 15. Appendix: Key File Reference

| File | Lines | Purpose |
|------|-------|---------|
| `app.py` | ~4500 | Complete application (routes, decorators, helpers, scheduler) |
| `constants.py` | ~50 | Centralized configuration |
| `data_paths.py` | ~20 | Path resolution |
| `migrate_users.py` | ~80 | One-time schema migration |
| `templates/*.html` | 23 files | All UI (Jinja2, no smart quotes) |
| `static/style.css` | ~800 | Complete design system |
| `models/*.onnx` | 2 files | Face recognition models |

---

*End of System Design Document*  
*Generated as production-ready specification for Smart Attendance System v2.0*