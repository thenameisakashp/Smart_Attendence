import tkinter as tk
from tkinter import ttk, messagebox
import json, os, re
import sqlite3
import cv2
import numpy as np
from pathlib import Path
from data_paths import DATA_DIR
from datetime import datetime
from camera_utils import open_camera

from database import (
    initialize_database,
    seed_default_categories,
    get_connection,
)

# ==================================================
# PATHS AND DATABASE INITIALIZATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = DATA_DIR
FEATURES_FILE = DATASET_DIR / "face_features.json"
DASHBOARD_DATABASE_FILE = DATASET_DIR / "dashboard_admin.db"

DETECTOR_MODEL = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = BASE_DIR / "models" / "face_recognition_sface_2021dec.onnx"

DATASET_DIR.mkdir(parents=True, exist_ok=True)

initialize_database()
seed_default_categories()


# ==================================================
# FACE DATABASE HELPERS
# ==================================================

def load_face_database():
    if not FEATURES_FILE.exists():
        return {}

    try:
        with open(FEATURES_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object.")

        return data

    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise RuntimeError(
            f"Unable to read face database:\n{error}"
        ) from error


def save_face_database(data):
    """Save face embeddings atomically to reduce the risk of JSON corruption."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    temporary_file = FEATURES_FILE.with_suffix(".json.tmp")

    try:
        with open(temporary_file, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)
            file.flush()
            import os
            os.fsync(file.fileno())
        temporary_file.replace(FEATURES_FILE)
    finally:
        if temporary_file.exists():
            try:
                temporary_file.unlink()
            except OSError:
                pass


def assign_registered_student_to_web_class(roll_number, section_id, parent_mobile=""):
    """Link a registration to its same-branch web class, refusing cross-branch memberships."""
    if not DASHBOARD_DATABASE_FILE.exists():
        return "unavailable"
    connection = None
    try:
        connection = sqlite3.connect(str(DASHBOARD_DATABASE_FILE), timeout=5)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("""INSERT INTO student_contacts(roll,parent_mobile,updated_at)
            VALUES(?,?,?) ON CONFLICT(roll) DO UPDATE SET
            parent_mobile=excluded.parent_mobile,updated_at=excluded.updated_at""",
            (roll_number, parent_mobile, datetime.now().isoformat(timespec="seconds")))
        connection.commit()
        with get_connection() as registration_db:
            student = registration_db.execute("""SELECT co.name AS branch
                FROM students st JOIN sections sec ON sec.id=st.section_id
                JOIN academic_levels al ON al.id=sec.academic_level_id
                JOIN courses co ON co.id=al.course_id
                WHERE st.roll_number=? AND st.section_id=? AND st.is_active=1""",
                (roll_number, section_id)).fetchone()
            mapping = registration_db.execute(
                "SELECT web_class_id FROM web_class_sync WHERE section_id=?",
                (section_id,),
            ).fetchone()
        if student is None or mapping is None:
            return "unmapped"

        web_class = connection.execute(
            "SELECT department FROM classes WHERE id=?", (mapping[0],)
        ).fetchone()
        if web_class is None or str(web_class[0]).strip().casefold() != str(student["branch"]).strip().casefold():
            return "branch_mismatch"

        conflicting_branches = connection.execute("""SELECT DISTINCT c.department
            FROM class_students cs JOIN classes c ON c.id=cs.class_id
            WHERE cs.roll=?""", (roll_number,)).fetchall()
        if any(str(row[0]).strip().casefold() != str(web_class[0]).strip().casefold()
               for row in conflicting_branches):
            return "branch_conflict"

        connection.execute(
            "INSERT OR IGNORE INTO class_students(class_id,roll,assigned_at) VALUES(?,?,?)",
            (mapping[0], roll_number, datetime.now().isoformat(timespec="seconds")),
        )
        connection.commit()
        return "assigned"
    except sqlite3.Error:
        # Registration remains successful if the dashboard database is unavailable.
        return "unavailable"
    finally:
        if connection is not None:
            connection.close()


def _normalize_embedding(value):
    """Return a finite, normalized 1-D embedding or None if invalid."""
    try:
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    if vector.size == 0 or not np.all(np.isfinite(vector)):
        return None
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return None
    return vector / norm


def find_similar_registered_face(new_embedding, face_database, threshold=0.363):
    """Compare a new SFace embedding against JSON and SQLite records.

    Returns (roll_number, name, similarity) for the strongest match when
    similarity reaches threshold, otherwise None. Inactive students are
    checked too, preventing re-registration under a different roll number.
    """
    new_vector = _normalize_embedding(new_embedding)
    if new_vector is None:
        raise RuntimeError("The captured face embedding is invalid.")

    candidates = {}

    # Read embeddings from JSON.
    for roll_number, record in (face_database or {}).items():
        if not isinstance(record, dict):
            continue
        vector = _normalize_embedding(record.get("feature"))
        if vector is not None:
            candidates[str(roll_number)] = {
                "name": str(record.get("name", "Unknown")),
                "feature": vector,
            }

    # Also read SQLite, in case the JSON and database are out of sync.
    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT roll_number, full_name, face_embedding
                FROM students
                """
            ).fetchall()
    except Exception as error:
        raise RuntimeError(
            f"Could not check existing student embeddings in SQLite: {error}"
        ) from error

    for row in rows:
        roll_number = str(row["roll_number"])
        raw_feature = row["face_embedding"]
        try:
            stored_feature = json.loads(raw_feature) if isinstance(raw_feature, str) else raw_feature
        except (json.JSONDecodeError, TypeError):
            continue
        vector = _normalize_embedding(stored_feature)
        if vector is not None:
            candidates[roll_number] = {
                "name": str(row["full_name"] or "Unknown"),
                "feature": vector,
            }

    best_match = None
    best_similarity = -1.0
    for roll_number, record in candidates.items():
        stored_vector = record["feature"]
        if stored_vector.shape != new_vector.shape:
            print(f"[DUPLICATE CHECK] Skipping {roll_number}: embedding dimensions do not match.")
            continue
        similarity = float(np.dot(new_vector, stored_vector))
        print(f"[DUPLICATE CHECK] New face vs {roll_number}: {similarity:.4f}")
        if similarity > best_similarity:
            best_similarity = similarity
            best_match = (roll_number, record["name"], similarity)

    print(f"[DUPLICATE CHECK] Best similarity: {best_similarity:.4f}")
    if best_match is not None and best_similarity >= threshold:
        print("[DUPLICATE CHECK] POSSIBLE DUPLICATE DETECTED")
        return best_match
    print("[DUPLICATE CHECK] No duplicate above threshold.")
    return None


# ==================================================
# CLASS DATA
# ==================================================

def get_classes():
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT
                s.id AS section_id,
                sem.semester_order AS semester_order,
                ec.name AS category,
                c.name AS course,
                s.name AS class_name,
                al.name AS academic_level,
                COALESCE(sem.name, 'No semester') AS semester,
                s.name AS section
            FROM sections s
            JOIN academic_levels al
                ON s.academic_level_id = al.id
            JOIN courses c
                ON al.course_id = c.id
            JOIN education_categories ec
                ON c.category_id = ec.id
            LEFT JOIN semesters sem
                ON s.semester_id = sem.id
            ORDER BY
                ec.name,
                c.name,
                al.level_order,
                sem.semester_order,
                s.name
            """
        ).fetchall()


# ==================================================
# FACE CAPTURE
# ==================================================

def capture_face_embedding():
    if not DETECTOR_MODEL.exists():
        raise FileNotFoundError(
            f"Face detector model not found:\n{DETECTOR_MODEL}"
        )

    if not RECOGNIZER_MODEL.exists():
        raise FileNotFoundError(
            f"Face recognition model not found:\n{RECOGNIZER_MODEL}"
        )

    detector = cv2.FaceDetectorYN_create(
        str(DETECTOR_MODEL),
        "",
        (320, 320),
        0.8,
        0.3,
        5000,
    )

    recognizer = cv2.FaceRecognizerSF_create(
        str(RECOGNIZER_MODEL),
        "",
    )

    cap = open_camera(cv2)

    features = []

    try:
        while len(features) < 30:
            ret, frame = cap.read()

            if not ret:
                raise RuntimeError("Could not read webcam frame.")

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            if faces is not None and len(faces) == 1:
                face = faces[0]

                # Require a reasonably large face for a usable embedding.
                if face[2] < 80 or face[3] < 80:
                    text = "Move closer to the camera"
                    color = (0, 165, 255)
                    cv2.putText(frame, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    cv2.putText(frame, "Press Q to cancel", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                    cv2.imshow("Student Face Registration", frame)
                    if cv2.waitKey(100) & 0xFF == ord("q"):
                        break
                    continue

                aligned_face = recognizer.alignCrop(frame, face)
                feature = recognizer.feature(aligned_face)
                features.append(feature.flatten().tolist())

                x, y, w, h = map(int, face[:4])

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2,
                )

                text = f"Samples: {len(features)}/30"
                color = (0, 255, 0)

            else:
                if faces is not None and len(faces) > 1:
                    text = "Only one person should be in frame"
                    color = (0, 0, 255)
                else:
                    text = "No face detected"
                    color = (0, 0, 255)

            cv2.putText(
                frame,
                text,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )

            cv2.putText(
                frame,
                "Press Q to cancel",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Student Face Registration", frame)

            if cv2.waitKey(100) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if len(features) < 5:
        return None

    average_feature = np.mean(
        np.asarray(features, dtype=np.float32),
        axis=0,
    )
    normalized_feature = _normalize_embedding(average_feature)
    if normalized_feature is None:
        raise RuntimeError("Could not create a valid face embedding. Please try again.")
    return normalized_feature.tolist()


# ==================================================
# STUDENT MANAGEMENT APPLICATION
# ==================================================

class StudentManager:

    def __init__(self, root):
        self.root = root
        self.root.title("Smart Attendance - Student Management")
        self.root.geometry("1150x720")
        self.root.minsize(950, 600)
        self.root.configure(bg="#0f172a")

        self.class_lookup = {}
        self.record_class_lookup = {}
        self.promotion_class_lookup = {}

        self.build_ui()
        self.refresh_classes()
        self.refresh_students()

    # --------------------------------------------------
    # USER INTERFACE
    # --------------------------------------------------

    def build_ui(self):
        tk.Label(
            self.root,
            text="STUDENT MANAGEMENT",
            font=("Segoe UI", 22, "bold"),
            bg="#0f172a",
            fg="#38bdf8",
        ).pack(pady=(18, 5))

        tk.Label(
            self.root,
            text="Register, view, deactivate, and reactivate students",
            font=("Segoe UI", 10),
            bg="#0f172a",
            fg="#cbd5e1",
        ).pack(pady=(0, 15))

        form = tk.Frame(self.root, bg="#1e293b")
        form.pack(fill="x", padx=25, pady=5)

        labels = ["Roll Number", "Full Name", "Parent Mobile (+country code)", "Branch · Class · Semester"]

        for column, label in enumerate(labels):
            tk.Label(
                form,
                text=label,
                bg="#1e293b",
                fg="white",
                font=("Segoe UI", 10, "bold"),
            ).grid(
                row=0,
                column=column,
                padx=12,
                pady=(15, 5),
                sticky="w",
            )

        self.roll_entry = ttk.Entry(form, width=22)
        self.roll_entry.grid(
            row=1, column=0, padx=12, pady=(0, 15), sticky="ew"
        )

        self.name_entry = ttk.Entry(form, width=28)
        self.name_entry.grid(
            row=1, column=1, padx=12, pady=(0, 15), sticky="ew"
        )

        self.parent_mobile_entry = ttk.Entry(form, width=22)
        self.parent_mobile_entry.grid(
            row=1, column=2, padx=12, pady=(0, 15), sticky="ew"
        )

        self.class_combo = ttk.Combobox(
            form,
            state="readonly",
            width=45,
        )
        self.class_combo.grid(
            row=1, column=3, padx=12, pady=(0, 15), sticky="ew"
        )

        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)
        form.columnconfigure(2, weight=1)
        form.columnconfigure(3, weight=2)

        buttons = tk.Frame(self.root, bg="#0f172a")
        buttons.pack(fill="x", padx=25, pady=12)

        ttk.Button(
            buttons,
            text="Register Student + Face",
            command=self.register_student,
        ).pack(side="left", padx=(0, 8))

        ttk.Button(
            buttons,
            text="Update Selected Student",
            command=self.update_selected_student,
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Deactivate Student",
            command=self.deactivate_student,
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Reactivate Student",
            command=self.reactivate_student,
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Refresh Classes",
            command=self.refresh_classes,
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="Refresh Students",
            command=self.refresh_students,
        ).pack(side="left", padx=5)

        promotion_frame = tk.Frame(self.root, bg="#0f172a")
        promotion_frame.pack(fill="x", padx=25, pady=(0, 6))
        tk.Label(promotion_frame, text="Promote selected students to:",
                 bg="#0f172a", fg="white").pack(side="left", padx=(0, 8))
        self.promotion_combo = ttk.Combobox(promotion_frame, state="readonly", width=55)
        self.promotion_combo.pack(side="left", padx=(0, 8))
        ttk.Button(promotion_frame, text="Promote to Next Semester",
                   command=self.promote_selected_students).pack(side="left")

        ttk.Button(
            buttons,
            text="Close",
            command=self.root.destroy,
        ).pack(side="right")

        filter_frame = tk.Frame(self.root, bg="#0f172a")
        filter_frame.pack(fill="x", padx=25, pady=(5, 0))

        tk.Label(
            filter_frame,
            text="Show:",
            bg="#0f172a",
            fg="white",
        ).pack(side="left", padx=(0, 8))

        self.status_filter = ttk.Combobox(
            filter_frame,
            state="readonly",
            values=("All Students", "Active Students", "Inactive Students"),
            width=20,
        )
        self.status_filter.current(0)
        self.status_filter.pack(side="left")
        self.status_filter.bind(
            "<<ComboboxSelected>>",
            lambda event: self.refresh_students(),
        )

        tk.Label(
            filter_frame,
            text="Branch:",
            bg="#0f172a",
            fg="white",
        ).pack(side="left", padx=(18, 8))
        self.branch_filter = ttk.Combobox(
            filter_frame,
            state="readonly",
            values=("All Branches",),
            width=18,
        )
        self.branch_filter.current(0)
        self.branch_filter.pack(side="left")
        self.branch_filter.bind(
            "<<ComboboxSelected>>",
            lambda event: self.update_record_class_filter(),
        )

        tk.Label(
            filter_frame,
            text="Class:",
            bg="#0f172a",
            fg="white",
        ).pack(side="left", padx=(18, 8))
        self.class_filter = ttk.Combobox(
            filter_frame,
            state="readonly",
            values=("All Classes",),
            width=28,
        )
        self.class_filter.current(0)
        self.class_filter.pack(side="left")
        self.class_filter.bind(
            "<<ComboboxSelected>>",
            lambda event: self.refresh_students(),
        )

        ttk.Button(
            filter_frame,
            text="Clear filters",
            command=self.clear_record_filters,
        ).pack(side="left", padx=(12, 0))

        table_frame = tk.Frame(self.root, bg="#1e293b")
        table_frame.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=(10, 15),
        )

        tk.Label(
            table_frame,
            text="STUDENT RECORDS",
            font=("Segoe UI", 12, "bold"),
            bg="#1e293b",
            fg="#38bdf8",
        ).pack(anchor="w", padx=12, pady=12)

        columns = (
            "roll_number",
            "full_name",
            "branch",
            "class_name",
            "semester",
            "status",
            "parent_mobile",
        )

        self.tree = ttk.Treeview(
            table_frame,
            columns=columns,
            show="headings",
            height=14,
            selectmode="extended",
        )

        headings = {
            "roll_number": "Roll Number",
            "full_name": "Student Name",
            "branch": "Branch",
            "class_name": "Class / Section",
            "semester": "Semester",
            "status": "Status",
            "parent_mobile": "Parent Mobile",
        }

        widths = {
            "roll_number": 100,
            "full_name": 150,
            "branch": 145,
            "class_name": 160,
            "semester": 105,
            "status": 90,
            "parent_mobile": 145,
        }

        for column in columns:
            self.tree.heading(column, text=headings[column])
            self.tree.column(
                column,
                width=widths[column],
                minwidth=65,
                anchor="w",
            )

        scrollbar = ttk.Scrollbar(
            table_frame,
            orient="vertical",
            command=self.tree.yview,
        )

        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<Control-a>", self.select_all_visible_students)

        self.tree.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(12, 0),
            pady=(0, 12),
        )

        scrollbar.pack(
            side="right",
            fill="y",
            padx=(0, 12),
            pady=(0, 12),
        )

        self.status_label = tk.Label(
            self.root,
            text="Ready",
            bg="#0f172a",
            fg="#94a3b8",
            anchor="w",
        )
        self.status_label.pack(fill="x", padx=27, pady=(0, 10))

    # --------------------------------------------------
    # LOAD CLASSES
    # --------------------------------------------------

    def refresh_classes(self):
        try:
            classes = get_classes()
            self.class_lookup.clear()
            self.promotion_class_lookup.clear()
            display_values = []
            promotion_values = []

            for row in classes:
                label = (
                    f"Branch {row['course']} | Class {row['class_name']} | "
                    f"{row['semester']}"
                )

                display_values.append(label)
                self.class_lookup[label] = row["section_id"]
                promotion_label = f"{row['course']} · {row['academic_level']} · {row['semester']} · {row['class_name']}"
                promotion_values.append(promotion_label)
                self.promotion_class_lookup[promotion_label] = row

            self.class_combo["values"] = display_values
            self.promotion_combo["values"] = promotion_values
            if promotion_values and not self.promotion_combo.get():
                self.promotion_combo.current(0)

            branches = sorted({str(row["course"]) for row in classes}, key=str.casefold)
            branch_values = ("All Branches", *branches)
            self.branch_filter["values"] = branch_values
            if self.branch_filter.get() not in branch_values:
                self.branch_filter.current(0)
            self.update_record_class_filter(classes, refresh=False)

            if display_values:
                self.class_combo.set("")
                self.status_label.config(
                    text=f"{len(display_values)} class/section options loaded. Choose the student's branch and class before registering."
                )
            else:
                self.class_combo.set("")
                self.status_label.config(
                    text="No classes available. Create a class first."
                )

        except Exception as error:
            messagebox.showerror(
                "Class Loading Error",
                str(error),
                parent=self.root,
            )

    def update_record_class_filter(self, classes=None, refresh=True):
        """Update class choices according to the selected branch."""
        try:
            classes = classes if classes is not None else get_classes()
            selected_branch = self.branch_filter.get()
            choices = {}
            for row in classes:
                branch = str(row["course"])
                if selected_branch != "All Branches" and branch.casefold() != selected_branch.casefold():
                    continue
                label = f"{row['class_name']} — {branch} — {row['semester']}"
                choices[label] = (branch, str(row["class_name"]), str(row["semester"]))

            self.record_class_lookup = choices
            values = ("All Classes", *sorted(choices, key=str.casefold))
            self.class_filter["values"] = values
            if self.class_filter.get() not in values:
                self.class_filter.current(0)
            if refresh:
                self.refresh_students()
        except Exception as error:
            messagebox.showerror(
                "Class Filter Error",
                str(error),
                parent=self.root,
            )

    def clear_record_filters(self):
        self.status_filter.current(0)
        self.branch_filter.current(0)
        self.update_record_class_filter(refresh=False)
        self.class_filter.current(0)
        self.refresh_students()

    def select_all_visible_students(self, _event=None):
        self.tree.selection_set(self.tree.get_children())
        return "break"

    # --------------------------------------------------
    # LOAD STUDENTS
    # --------------------------------------------------

    def refresh_students(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        selected_filter = self.status_filter.get()
        self.student_section_lookup = {}

        query = """
            SELECT
                st.roll_number,
                st.full_name,
                st.parent_mobile,
                st.section_id,
                ec.name AS category,
                c.name AS course,
                c.name AS branch,
                s.name AS class_name,
                al.name AS academic_level,
                COALESCE(sem.name, 'No semester') AS semester,
                s.name AS section,
                st.is_active
            FROM students st
            JOIN sections s
                ON st.section_id = s.id
            JOIN academic_levels al
                ON s.academic_level_id = al.id
            JOIN courses c
                ON al.course_id = c.id
            JOIN education_categories ec
                ON c.category_id = ec.id
            LEFT JOIN semesters sem
                ON s.semester_id = sem.id
        """

        conditions = []
        params = []
        if selected_filter == "Active Students":
            conditions.append("st.is_active = 1")
        elif selected_filter == "Inactive Students":
            conditions.append("st.is_active = 0")

        selected_branch = self.branch_filter.get()
        if selected_branch and selected_branch != "All Branches":
            conditions.append("upper(trim(c.name)) = upper(trim(?))")
            params.append(selected_branch)

        selected_class = self.record_class_lookup.get(self.class_filter.get())
        if selected_class:
            conditions.extend([
                "upper(trim(c.name)) = upper(trim(?))",
                "upper(trim(s.name)) = upper(trim(?))",
                "upper(trim(COALESCE(sem.name, 'No semester'))) = upper(trim(?))",
            ])
            params.extend(selected_class)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY st.full_name"

        try:
            with get_connection() as connection:
                rows = connection.execute(query, params).fetchall()

            for row in rows:
                status = "Active" if row["is_active"] else "Inactive"

                self.tree.insert(
                    "",
                    "end",
                    values=(
                        row["roll_number"],
                        row["full_name"],
                        row["branch"],
                        row["class_name"],
                        row["semester"],
                        status,
                        row["parent_mobile"] or "—",
                    ),
                )
                self.student_section_lookup[row["roll_number"]] = row["section_id"]

            self.status_label.config(
                text=f"Showing {len(rows)} student record(s)."
            )

        except Exception as error:
            messagebox.showerror(
                "Student Loading Error",
                str(error),
                parent=self.root,
            )

    # --------------------------------------------------
    # REGISTER STUDENT
    # --------------------------------------------------

    def register_student(self):
        roll_number = self.roll_entry.get().strip()
        full_name = self.name_entry.get().strip()
        parent_mobile = self.parent_mobile_entry.get().strip()
        selected_class = self.class_combo.get()

        if not roll_number or not full_name or not parent_mobile:
            messagebox.showwarning(
                "Missing Information",
                "Enter the roll number, full name, and parent mobile number.",
                parent=self.root,
            )
            return

        import re
        if not re.fullmatch(r"\+[1-9]\d{7,14}", parent_mobile):
            messagebox.showwarning(
                "Invalid Mobile Number",
                "Enter the number in international format, for example +14155552671.",
                parent=self.root,
            )
            return

        if not selected_class or selected_class not in self.class_lookup:
            messagebox.showwarning(
                "Select Class",
                "Select an existing class/section.",
                parent=self.root,
            )
            return

        section_id = self.class_lookup[selected_class]

        try:
            with get_connection() as connection:
                existing = connection.execute(
                    """
                    SELECT id, is_active
                    FROM students
                    WHERE roll_number = ?
                    """,
                    (roll_number,),
                ).fetchone()

            if existing:
                if existing["is_active"] == 0:
                    messagebox.showwarning(
                        "Student Is Inactive",
                        "This roll number already belongs to an inactive "
                        "student. Use Reactivate Student instead.",
                        parent=self.root,
                    )
                else:
                    messagebox.showerror(
                        "Duplicate Roll Number",
                        "This roll number is already registered.",
                        parent=self.root,
                    )
                return

            face_database = load_face_database()

            if roll_number in face_database:
                messagebox.showerror(
                    "Existing Face Record",
                    "This roll number already exists in face_features.json. "
                    "Check the records before registering again.",
                    parent=self.root,
                )
                return

            self.status_label.config(
                text="Face capture in progress..."
            )
            self.root.update_idletasks()

            embedding = capture_face_embedding()

            if embedding is None:
                messagebox.showwarning(
                    "Registration Cancelled",
                    "At least five face samples are required.",
                    parent=self.root,
                )
                self.status_label.config(text="Registration cancelled.")
                return

            # Detect duplicate faces BEFORE changing JSON or SQLite.
            self.status_label.config(text="Checking existing face records...")
            self.root.update_idletasks()
            duplicate = find_similar_registered_face(
                embedding,
                face_database,
                threshold=0.363,
            )
            if duplicate is not None:
                duplicate_roll, duplicate_name, similarity = duplicate
                messagebox.showerror(
                    "Possible Duplicate Face",
                    "This face resembles an existing student record.\n\n"
                    f"Existing student: {duplicate_name}\n"
                    f"Roll number: {duplicate_roll}\n"
                    f"Cosine similarity: {similarity:.4f}\n\n"
                    "Registration has been cancelled. Verify the record "
                    "before trying again.",
                    parent=self.root,
                )
                self.status_label.config(text=f"Possible duplicate detected: {duplicate_roll}")
                return

            # Back up the existing JSON file before changing it.
            previous_json = (
                FEATURES_FILE.read_text(encoding="utf-8")
                if FEATURES_FILE.exists()
                else None
            )

            face_database[roll_number] = {
                "name": full_name,
                "feature": embedding,
            }

            try:
                save_face_database(face_database)

                with get_connection() as connection:
                    connection.execute(
                        """
                        INSERT INTO students (
                            roll_number,
                            full_name,
                            parent_mobile,
                            section_id,
                            face_embedding,
                            is_active
                        )
                        VALUES (?, ?, ?, ?, ?, 1)
                        """,
                        (
                            roll_number,
                            full_name,
                            parent_mobile,
                            section_id,
                            json.dumps(embedding),
                        ),
                    )

            except Exception:
                # Restore the previous face JSON if the database insert fails.
                if previous_json is None:
                    if FEATURES_FILE.exists():
                        FEATURES_FILE.unlink()
                else:
                    FEATURES_FILE.write_text(
                        previous_json,
                        encoding="utf-8",
                    )
                raise

            link_status = assign_registered_student_to_web_class(
                roll_number, section_id, parent_mobile
            )

            assignment_message = {
                "assigned": "Assigned to the matching dashboard class.",
                "branch_conflict": "Dashboard assignment was blocked because this student already has a class membership in another branch. Remove the conflicting membership before assigning them.",
                "branch_mismatch": "Dashboard assignment was blocked because the selected registration branch does not match the mirrored class branch.",
                "unmapped": "No matching dashboard class was found. Return to the class Students page to assign this student.",
                "unavailable": "Student registration succeeded, but the dashboard could not be reached for automatic assignment.",
            }.get(link_status, "Return to the class Students page to assign this student.")

            messagebox.showinfo(
                "Success",
                f"Student registered successfully!\n\n"
                f"Name: {full_name}\n"
                f"Roll Number: {roll_number}\n"
                + assignment_message,
                parent=self.root,
            )

            self.roll_entry.delete(0, tk.END)
            self.name_entry.delete(0, tk.END)
            self.parent_mobile_entry.delete(0, tk.END)

            self.refresh_students()
            self.status_label.config(text="Student registered successfully.")

        except Exception as error:
            messagebox.showerror(
                "Registration Error",
                str(error),
                parent=self.root,
            )
            self.status_label.config(text="Registration failed.")

    # --------------------------------------------------
    # UPDATE STUDENT DETAILS
    # --------------------------------------------------

    def update_selected_student(self):
        selected = self.tree.selection()
        if len(selected) != 1:
            messagebox.showwarning("Select One Student", "Select exactly one student to update.", parent=self.root)
            return
        roll = self.tree.item(selected[0], "values")[0]
        with get_connection() as connection:
            student = connection.execute(
                "SELECT full_name,parent_mobile FROM students WHERE roll_number=?", (roll,)
            ).fetchone()
        if not student:
            messagebox.showerror("Student Not Found", "The selected student no longer exists.", parent=self.root)
            return

        dialog = tk.Toplevel(self.root)
        dialog.title(f"Update Student — {roll}")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.resizable(False, False)
        tk.Label(dialog, text=f"Roll Number: {roll}").grid(row=0, column=0, columnspan=2, padx=14, pady=(14, 8), sticky="w")
        tk.Label(dialog, text="Student name").grid(row=1, column=0, padx=14, pady=7, sticky="w")
        name_entry = ttk.Entry(dialog, width=34)
        name_entry.insert(0, student["full_name"])
        name_entry.grid(row=1, column=1, padx=14, pady=7)
        tk.Label(dialog, text="Parent mobile (+country code)").grid(row=2, column=0, padx=14, pady=7, sticky="w")
        phone_entry = ttk.Entry(dialog, width=34)
        phone_entry.insert(0, student["parent_mobile"] or "")
        phone_entry.grid(row=2, column=1, padx=14, pady=7)

        def save_changes():
            name = name_entry.get().strip()
            phone = phone_entry.get().strip()
            import re
            if not name or len(name) > 120:
                messagebox.showwarning("Invalid Name", "Enter a student name up to 120 characters.", parent=dialog)
                return
            if not re.fullmatch(r"\+[1-9]\d{7,14}", phone):
                messagebox.showwarning("Invalid Mobile Number", "Use international format, for example +919876543210.", parent=dialog)
                return
            try:
                with get_connection() as connection:
                    connection.execute("UPDATE students SET full_name=?,parent_mobile=? WHERE roll_number=?",
                                       (name, phone, roll))
                face_data = load_face_database()
                if roll in face_data and isinstance(face_data[roll], dict):
                    face_data[roll]["name"] = name
                    save_face_database(face_data)
                if DASHBOARD_DATABASE_FILE.exists():
                    try:
                        with sqlite3.connect(str(DASHBOARD_DATABASE_FILE), timeout=5) as dashboard:
                            dashboard.execute("INSERT INTO student_contacts(roll,parent_mobile,updated_at) VALUES(?,?,?) "
                                              "ON CONFLICT(roll) DO UPDATE SET parent_mobile=excluded.parent_mobile,updated_at=excluded.updated_at",
                                              (roll, phone, datetime.now().isoformat(timespec="seconds")))
                            dashboard.execute("INSERT INTO student_overrides(roll,display_name,updated_at) VALUES(?,?,?) "
                                              "ON CONFLICT(roll) DO UPDATE SET display_name=excluded.display_name,updated_at=excluded.updated_at",
                                              (roll, name, datetime.now().isoformat(timespec="seconds")))
                    except sqlite3.Error as sync_error:
                        messagebox.showwarning("Dashboard Sync", f"Local details were updated, but dashboard sync failed: {sync_error}", parent=dialog)
                dialog.destroy()
                self.refresh_students()
                self.status_label.config(text=f"Updated details for {roll}.")
            except Exception as error:
                messagebox.showerror("Update Failed", str(error), parent=dialog)

        ttk.Button(dialog, text="Save Changes", command=save_changes).grid(row=3, column=1, padx=14, pady=14, sticky="e")
        ttk.Button(dialog, text="Cancel", command=dialog.destroy).grid(row=3, column=0, padx=14, pady=14, sticky="w")

    # --------------------------------------------------
    # PROMOTE SELECTED STUDENTS
    # --------------------------------------------------

    def promote_selected_students(self):
        selected = self.tree.selection()
        if not selected:
            messagebox.showwarning("Select Students", "Select one or more students from the same class first.", parent=self.root)
            return
        target = self.promotion_class_lookup.get(self.promotion_combo.get())
        if not target:
            messagebox.showwarning("Select Destination", "Choose a destination class.", parent=self.root)
            return
        rolls = [str(self.tree.item(item, "values")[0]) for item in selected]
        placeholders = ",".join("?" for _ in rolls)
        try:
            with get_connection() as connection:
                current = connection.execute(f"""SELECT st.roll_number,st.is_active,s.id AS section_id,
                    al.course_id,al.id AS level_id,sem.semester_order,sem.name AS semester_name
                    FROM students st JOIN sections s ON s.id=st.section_id
                    JOIN academic_levels al ON al.id=s.academic_level_id
                    LEFT JOIN semesters sem ON sem.id=s.semester_id
                    WHERE st.roll_number IN ({placeholders})""", rolls).fetchall()
                target_row = connection.execute("""SELECT s.id AS section_id,al.course_id,
                    al.id AS level_id,sem.semester_order,sem.name AS semester_name
                    FROM sections s JOIN academic_levels al ON al.id=s.academic_level_id
                    JOIN semesters sem ON sem.id=s.semester_id WHERE s.id=?""",
                    (target["section_id"],)).fetchone()
                if len(current) != len(rolls) or not target_row:
                    raise ValueError("Could not find every selected student or the destination class.")
                if any(not row["is_active"] for row in current):
                    raise ValueError("Inactive students cannot be promoted.")
                source_sections = {row["section_id"] for row in current}
                if len(source_sections) != 1:
                    raise ValueError("Select students from one current class at a time.")
                source = current[0]
                source_match = re.search(r"\d+", str(source["semester_name"] or ""))
                target_match = re.search(r"\d+", str(target_row["semester_name"] or ""))
                source_semester = int(source_match.group()) if source_match else source["semester_order"]
                target_semester = int(target_match.group()) if target_match else target_row["semester_order"]
                if source_semester is None or target_semester != source_semester + 1:
                    raise ValueError("Students can move only to the immediately following semester. For example, Semester 2 can move to Semester 3, but Semester 1 cannot move directly to Semester 3.")
                if source["course_id"] != target_row["course_id"] or source["level_id"] != target_row["level_id"]:
                    raise ValueError("The destination must be in the same branch and academic level.")
                if source["section_id"] == target_row["section_id"]:
                    raise ValueError("Choose a different destination class.")
                source_section_id = source["section_id"]
                connection.execute(f"UPDATE students SET section_id=? WHERE roll_number IN ({placeholders})",
                                    [target_row["section_id"], *rolls])

            # Move matching dashboard memberships when the timetable dashboard is in use.
            if DASHBOARD_DATABASE_FILE.exists():
                try:
                    with get_connection() as legacy:
                        source_map = legacy.execute("SELECT web_class_id FROM web_class_sync WHERE section_id=?",
                                                    (source_section_id,)).fetchone()
                        target_map = legacy.execute("SELECT web_class_id FROM web_class_sync WHERE section_id=?",
                                                    (target_row["section_id"],)).fetchone()
                    if target_map:
                        with sqlite3.connect(str(DASHBOARD_DATABASE_FILE), timeout=5) as dashboard:
                            for roll in rolls:
                                if source_map:
                                    dashboard.execute("DELETE FROM class_students WHERE class_id=? AND roll=?",
                                                      (source_map[0], roll))
                                dashboard.execute("INSERT OR IGNORE INTO class_students(class_id,roll,assigned_at) VALUES(?,?,?)",
                                                  (target_map[0], roll, datetime.now().isoformat(timespec="seconds")))
                except sqlite3.Error as sync_error:
                    messagebox.showwarning("Dashboard Sync", f"Local promotion succeeded, but dashboard class sync failed: {sync_error}", parent=self.root)
            self.refresh_classes()
            self.refresh_students()
            self.status_label.config(text=f"Promoted {len(rolls)} student(s) to {target['semester']}.")
            messagebox.showinfo("Promotion Complete", f"Moved {len(rolls)} student(s) to {target['semester']} — {target['class_name']}.", parent=self.root)
        except Exception as error:
            messagebox.showerror("Promotion Not Completed", str(error), parent=self.root)

    # --------------------------------------------------
    # DEACTIVATE STUDENT (SOFT DELETE)
    # --------------------------------------------------

    def deactivate_student(self):
        selected = self.tree.selection()

        if not selected:
            messagebox.showwarning(
                "Select Student",
                "Select a student from the table first.",
                parent=self.root,
            )
            return

        values = self.tree.item(selected[0], "values")
        roll_number = values[0]
        student_name = values[1]
        current_status = values[5]

        if current_status == "Inactive":
            messagebox.showinfo(
                "Already Inactive",
                "This student is already inactive.",
                parent=self.root,
            )
            return

        confirm = messagebox.askyesno(
            "Confirm Deactivation",
            f"Deactivate {student_name}?\n\n"
            f"Roll Number: {roll_number}\n\n"
            "Historical attendance will be preserved.",
            parent=self.root,
        )

        if not confirm:
            return

        try:
            with get_connection() as connection:
                result = connection.execute(
                    """
                    UPDATE students
                    SET is_active = 0
                    WHERE roll_number = ? AND is_active = 1
                    """,
                    (roll_number,),
                )

            if result.rowcount == 0:
                messagebox.showinfo(
                    "No Change",
                    "The student was already inactive or was not found.",
                    parent=self.root,
                )
                return

            self.refresh_students()

            messagebox.showinfo(
                "Student Deactivated",
                f"{student_name} is now inactive.\n\n"
                "Historical attendance has been preserved.",
                parent=self.root,
            )

        except Exception as error:
            messagebox.showerror(
                "Deactivation Error",
                str(error),
                parent=self.root,
            )

    # --------------------------------------------------
    # REACTIVATE STUDENT
    # --------------------------------------------------

    def reactivate_student(self):
        selected = self.tree.selection()

        if not selected:
            messagebox.showwarning(
                "Select Student",
                "Select an inactive student from the table first.",
                parent=self.root,
            )
            return

        values = self.tree.item(selected[0], "values")
        roll_number = values[0]
        student_name = values[1]
        current_status = values[5]

        if current_status == "Active":
            messagebox.showinfo(
                "Already Active",
                "This student is already active.",
                parent=self.root,
            )
            return

        confirm = messagebox.askyesno(
            "Confirm Reactivation",
            f"Reactivate {student_name}?\n\n"
            f"Roll Number: {roll_number}",
            parent=self.root,
        )

        if not confirm:
            return

        try:
            with get_connection() as connection:
                result = connection.execute(
                    """
                    UPDATE students
                    SET is_active = 1
                    WHERE roll_number = ? AND is_active = 0
                    """,
                    (roll_number,),
                )

            if result.rowcount == 0:
                messagebox.showinfo(
                    "No Change",
                    "The student was already active or was not found.",
                    parent=self.root,
                )
                return

            self.refresh_students()

            messagebox.showinfo(
                "Student Reactivated",
                f"{student_name} has been reactivated.",
                parent=self.root,
            )

        except Exception as error:
            messagebox.showerror(
                "Reactivation Error",
                str(error),
                parent=self.root,
            )


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":
    root = tk.Tk()
    app = StudentManager(root)

    def bring_student_manager_forward():
        root.deiconify()
        root.state("normal")
        root.attributes("-topmost", True)
        root.lift()
        root.focus_force()
        root.after(1800, lambda: root.attributes("-topmost", False))

    root.after(150, bring_student_manager_forward)
    print("Student Manager window ready.", flush=True)
    root.mainloop()
