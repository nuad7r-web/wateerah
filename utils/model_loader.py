import json
from pathlib import Path
import joblib
import streamlit as st


@st.cache_resource(show_spinner=False)
def load_model_artifacts(project_root: Path) -> dict:
  """تحميل نموذج K-Means وأداة StandardScaler وبيانات IQR الوصفية."""
  models_dir = project_root / "models"
  model_path = models_dir / "kmeans_model.joblib"
  scaler_path = models_dir / "scaler.joblib"
  metadata_path = models_dir / "model_metadata.json"

  missing_files = [
      p.name
      for p in [model_path, scaler_path, metadata_path]
      if not p.exists() or p.stat().st_size == 0
  ]
  if missing_files:
    raise FileNotFoundError(
        "Model artifacts not yet exported to models/: "
        + ", ".join(missing_files)
    )

  model = joblib.load(model_path)
  scaler = joblib.load(scaler_path)
  metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

  for key in ["features", "iqr_lower", "iqr_upper"]:
    if key not in metadata:
      raise ValueError(f"model_metadata.json is missing required key: '{key}'")

  return {
      "model": model,
      "scaler": scaler,
      "metadata": metadata,
  }