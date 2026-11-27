from pathlib import Path
import pandas as pd
import streamlit as st

DATA_FILE_NAME = "cleaned_students_data.csv"

# الخصائص الأربع المعتمدة فعلياً في نموذج التعلم الآلي
FEATURES = [
    "study_hours_per_day",
    "class_attendance_percent",
    "sleep_hours",
    "screen_time_hours",
]

FEATURE_LABELS = {
    "study_hours_per_day": "Study Hours per Day",
    "class_attendance_percent": "Class Attendance (%)",
    "sleep_hours": "Sleep Hours per Day",
    "screen_time_hours": "Screen Time per Day (Hours)",
    "GPA": "GPA",
}

CLUSTER_DESCRIPTIONS = {
    0: {
        "title": "Pattern 0: Lower Study Hours & Attendance",
        "summary": (
            "Characterized by lower average daily study hours and lower class"
            " attendance compared to the other groups, with moderate sleep and"
            " screen time."
        ),
    },
    1: {
        "title": "Pattern 1: Higher Study Hours & Longer Sleep",
        "summary": (
            "Characterized by higher daily study hours, high class attendance,"
            " and longer sleep duration alongside relatively higher screen"
            " time."
        ),
    },
    2: {
        "title": "Pattern 2: Higher Study Hours & Lower Screen Time",
        "summary": (
            "Characterized by higher daily study hours, high class attendance,"
            " and noticeably lower daily screen time."
        ),
    },
}


def _find_csv(project_root: Path, filename: str) -> Path | None:
  """البحث عن ملف CSV في data/ أو modeling_results/ أو المجلد الرئيسي."""
  candidates = [
      project_root / "data" / filename,
      project_root / "modeling_results" / filename,
      project_root / filename,
  ]
  for path in candidates:
    if path.exists() and path.stat().st_size > 0:
      return path
  return None


@st.cache_data(show_spinner=False)
def load_dataset(project_root: Path) -> pd.DataFrame:
  """تحميل مجموعة البيانات النظيفة والتحقق من وجود الأعمدة الأربعة."""
  csv_path = _find_csv(project_root, DATA_FILE_NAME)
  if csv_path is None:
    raise FileNotFoundError(
        f"Dataset '{DATA_FILE_NAME}' not found or empty in data/ folder."
    )
  df = pd.read_csv(csv_path)
  missing = [col for col in FEATURES if col not in df.columns]
  if missing:
    raise ValueError(f"Missing required modeling columns: {', '.join(missing)}")
  return df


@st.cache_data(show_spinner=False)
def load_result_table(project_root: Path, filename: str) -> pd.DataFrame | None:
  """تحميل أي جدول من جداول نتائج النمذجة بأمان."""
  csv_path = _find_csv(project_root, filename)
  if csv_path is None:
    return None
  return pd.read_csv(csv_path)