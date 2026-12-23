"""Legacy desktop class selector and launcher for the shared camera workflow."""
from datetime import datetime, timedelta
from pathlib import Path
import subprocess
import sys
import time
import tkinter as tk
from tkinter import messagebox, ttk

from data_paths import DATA_DIR
from database import get_connection, initialize_database

BASE_DIR = Path(__file__).resolve().parent


def main():
    initialize_database()
    with get_connection() as conn:
        sections = conn.execute("""SELECT sec.id,sec.name,co.name AS branch,sem.name AS semester
            FROM sections sec JOIN academic_levels al ON al.id=sec.academic_level_id
            JOIN courses co ON co.id=al.course_id
            LEFT JOIN semesters sem ON sem.id=sec.semester_id
            ORDER BY co.name,sem.semester_order,sec.name""").fetchall()
    root = tk.Tk()
    root.title("Smart Attendance - Start Class Attendance")
    root.geometry("520x280")
    root.resizable(False, False)
    root.columnconfigure(0, weight=1)
    ttk.Label(root, text="Start class attendance", font=("Segoe UI", 16, "bold")).grid(
        row=0, column=0, padx=20, pady=(20, 12), sticky="w")
    ttk.Label(root, text="Select a class and enter the subject for this session.").grid(
        row=1, column=0, padx=20, sticky="w")
    values = [f"{row['name']} — {row['branch']} — {row['semester'] or 'No semester'}" for row in sections]
    selected = tk.StringVar(value=values[0] if values else "")
    picker = ttk.Combobox(root, textvariable=selected, values=values, state="readonly", width=58)
    picker.grid(row=2, column=0, padx=20, pady=(12, 8), sticky="ew")
    subject = tk.StringVar()
    ttk.Label(root, text="Subject").grid(row=3, column=0, padx=20, sticky="w")
    subject_entry = ttk.Entry(root, textvariable=subject, width=60)
    subject_entry.grid(row=4, column=0, padx=20, pady=(4, 14), sticky="ew")

    def start():
        index = picker.current()
        subject_name = subject.get().strip()
        if index < 0 or not subject_name:
            messagebox.showerror("Missing details", "Choose a class and enter a subject.", parent=root)
            return
        section_id = sections[index]["id"]
        now = datetime.now()
        with get_connection() as conn:
            session_id = conn.execute("""INSERT INTO attendance_sessions
                (section_id,subject,session_date,start_time,end_time,status)
                VALUES(?,?,?,?,?,'running')""",
                (section_id, subject_name, now.date().isoformat(), now.strftime("%H:%M"),
                 (now + timedelta(minutes=60)).strftime("%H:%M"))).lastrowid
        python_exe = BASE_DIR / ".venv" / "Scripts" / "python.exe"
        executable = str(python_exe) if python_exe.is_file() else sys.executable
        log_dir = DATA_DIR / "launch_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = (log_dir / f"legacy_attendance_{session_id}.log").open("w", encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0) if sys.platform == "win32" else 0
        try:
            process = subprocess.Popen([executable, str(BASE_DIR / "class_attendance_web.py"),
                                        "--legacy-session-id", str(session_id),
                                        "--legacy-section-id", str(section_id)], cwd=BASE_DIR,
                                       stdin=subprocess.DEVNULL, stdout=log_file,
                                       stderr=subprocess.STDOUT, creationflags=flags)
            time.sleep(1.5)
            if process.poll() is not None:
                with get_connection() as conn:
                    conn.execute("UPDATE attendance_sessions SET status='failed' WHERE id=?", (session_id,))
                log_file.close()
                messagebox.showerror("Attendance failed", f"Camera process exited. See {log_dir} for the launch log.", parent=root)
                return
        except Exception:
            with get_connection() as conn:
                conn.execute("UPDATE attendance_sessions SET status='failed' WHERE id=?", (session_id,))
            log_file.close()
            raise
        log_file.close()
        root.destroy()

    buttons = ttk.Frame(root)
    buttons.grid(row=5, column=0, padx=20, sticky="e")
    ttk.Button(buttons, text="Cancel", command=root.destroy).pack(side="right", padx=(8, 0))
    ttk.Button(buttons, text="Start camera", command=start).pack(side="right")
    if not sections:
        picker.configure(state="disabled")
        subject_entry.configure(state="disabled")
        messagebox.showinfo("No classes", "Create a class in Student Manager before starting attendance.", parent=root)
    root.mainloop()


if __name__ == "__main__":
    main()
