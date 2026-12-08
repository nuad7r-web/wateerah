from pathlib import Path
import streamlit as st


def render(root: Path) -> None:
  st.markdown(
      '<div class="eyebrow">ACADEMIC DOCUMENTATION</div>',
      unsafe_allow_html=True,
  )
  st.title("About Wateerah | وتيرة")
  st.write(
      "**Study Habits Analysis Using Unsupervised Machine Learning** — a"
      " university Machine Learning project developed for **CSC 418**."
  )

  st.markdown("### Problem Statement & Research Question")
  st.info(
      "**Research Question:** Can unsupervised machine learning algorithms"
      " identify meaningful patterns among university students based on their"
      " daily study hours, class attendance, sleep duration, and screen time?"
  )

  st.markdown("### Dataset & Preprocessing Methodology")
  st.markdown("""
        - **Dataset:** `cleaned_students_data.csv` containing **10,000 student records** across **15 attributes** with zero missing values and zero duplicate rows.
        - **Clustering Inputs (4 Features):** `study_hours_per_day`, `class_attendance_percent`, `sleep_hours`, and `screen_time_hours`.
        - **Post-Hoc Descriptive Variable:** `GPA` is excluded from model training and used strictly to examine academic averages across discovered clusters.
        - **Data Partitioning:** 60% Training (6,000), 20% Validation (2,000), and 20% Testing (2,000) with `random_state = 42`.
        - **Leakage-Free Preprocessing:** IQR outlier clipping thresholds and `StandardScaler` parameters are fitted strictly on the training set before transforming validation, test, and new user inputs.
        """)

  st.markdown("### Team Contributions (4 Students)")
  team = [
      (
          "Bushra Saleh",
          "Exploratory Data Analysis (EDA), data cleaning, and initial feature"
          " inspection.",
      ),
      (
          "Lujain Saad",
          "Data partitioning, IQR outlier handling, and StandardScaler"
          " preprocessing pipeline.",
      ),
      (
          "Nouran Mohammed",
          "Clustering model training (K-Means, Ward, GMM), metric evaluation,"
          " and cluster profiling.",
      ),
      (
          "Salma Atef",
          "UI/UX design, Streamlit web architecture, interactive Plotly"
          " dashboards, and ML integration.",
      ),
  ]
  for person, role in team:
    st.markdown(
        f"<div class='team-row'><b>{person}</b><span>{role}</span></div>",
        unsafe_allow_html=True,
    )

  st.markdown("### Methodological Limitations")
  st.write(
      "1. **Moderate Cluster Separation:** Silhouette scores around ~0.22"
      " indicate overlapping behavioral boundaries rather than rigid, isolated"
      " groups.\n2. **Feature Scope:** Only four behavioral features are"
      " modeled; psychological, socioeconomic, and course-difficulty factors"
      " are not captured.\n3. **Descriptive Nature:** Unsupervised clusters"
      " describe statistical similarity in habits and do not establish"
      " causal links with GPA."
  )
  st.caption("Course: CSC 418 — Machine Learning")
