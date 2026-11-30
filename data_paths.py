"""Shared runtime data locations for all Smart Attendance workflows."""
import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("SMART_ATTENDANCE_DATA_DIR", BASE_DIR / "dataset")).expanduser()
if not DATA_DIR.is_absolute():
    DATA_DIR = (BASE_DIR / DATA_DIR).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

ATTENDANCE_DIR = DATA_DIR / "attendance_records"
ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)
