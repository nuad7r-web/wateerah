from pathlib import Path
import streamlit as st
from utils.data_loader import FEATURES, load_dataset


def render(root: Path) -> None:
  st.markdown(
      '<div class="eyebrow">CSC 418 · MACHINE LEARNING PROJECT</div>',
      unsafe_allow_html=True,
  )
  st.markdown(
      '<h1 class="hero-title">وتيرة | <span>Wateerah</span></h1>',
      unsafe_allow_html=True,
  )
  st.markdown(
      '<p class="hero-copy"><b>Study Habits Analysis Using Unsupervised'
      " Machine Learning.</b> An interactive academic analytics platform that"
      " identifies behavioral patterns among university students based on daily"
      " study hours, class attendance, sleep duration, and screen time.</p>",
      unsafe_allow_html=True,
  )

  cta1, cta2, _ = st.columns([1.25, 1.25, 2.5])
  with cta1:
    if st.button(
        "🧭 Analyze My Habits", type="primary", use_container_width=True
    ):
      st.session_state["nav_page"] = "Analyze My Habits"
      st.rerun()
  with cta2:
    if st.button("📊 Explore Dashboard", use_container_width=True):
      st.session_state["nav_page"] = "Dashboard"
      st.rerun()

  st.markdown("<br>", unsafe_allow_html=True)

  left, right = st.columns([1, 1], gap="large")
  with left:
    st.markdown(
        """
            <div class="hero-panel">
                <h3 style="margin-top:0;">Research Question & Objective</h3>
                <p><b>Research Question:</b> Can unsupervised machine learning algorithms identify meaningful behavioral patterns among university students based on their daily study hours, class attendance, sleep duration, and screen time?</p>
                <p><b>Objective:</b> Analyze 10,000 student records, compare K-Means, Hierarchical (Ward), and Gaussian Mixture Models, and present discovered clusters interactively.</p>
                <div class="tag-row">
                    <span>4 Behavioral Features</span>
                    <span>Unsupervised Clustering</span>
                    <span>K-Means (K=3)</span>
                </div>
            </div>
            """,
        unsafe_allow_html=True,
    )

  with right:
    st.markdown(
        """
            <div class="feature-panel">
                <h4 style="margin-top:0;">How Wateerah Works</h4>
                <div class="step-row">
                    <div class="step-number">01</div>
                    <div><b>Behavioral Feature Selection</b><div class="muted">Analyzes 4 core habits: Study Hours, Class Attendance, Sleep Hours, and Screen Time.</div></div>
                </div>
                <div class="step-row">
                    <div class="step-number">02</div>
                    <div><b>Rigorous Preprocessing</b><div class="muted">Applies training-set IQR outlier clipping and StandardScaler normalization (60/20/20 split).</div></div>
                </div>
                <div class="step-row">
                    <div class="step-number">03</div>
                    <div><b>Cluster Discovery & Profiling</b><div class="muted">Groups students into 3 behavioral patterns using K-Means and evaluates GPA separately.</div></div>
                </div>
            </div>
            """,
        unsafe_allow_html=True,
    )

  st.markdown("## Project Snapshot")
  try:
    df = load_dataset(root)
    a, b, c, d = st.columns(4)
    a.metric("Student Records", f"{len(df):,}")
    b.metric("Clustering Features", str(len(FEATURES)))
    c.metric("Detected Clusters", "3 (K-Means)")
    d.metric("Data Split", "60% / 20% / 20%")
  except Exception as exc:  # noqa: BLE001
    st.warning(f"Dataset summary unavailable: {exc}")

  st.markdown("## Platform Modules")
  cards = st.columns(3)
  card_content = [
      (
          "01",
          "Interactive Dashboard",
          (
              "Explore distributions, correlations, and cluster profile"
              " comparisons from the real CSV files."
          ),
      ),
      (
          "02",
          "Analyze My Habits",
          (
              "Enter your 4 daily study habit metrics to compare your routine"
              " against the learned clusters."
          ),
      ),
      (
          "03",
          "Model Insights",
          (
              "Compare K-Means, Ward Hierarchical, and GMM metrics, plus K=2 vs"
              " K=3 selection analysis."
          ),
      ),
  ]
  for col, (number, title, body) in zip(cards, card_content):
    with col:
      st.markdown(
          f"<div class='info-card'><div class='card-number'>{number}</div>"
          f"<h4>{title}</h4><p>{body}</p></div>",
          unsafe_allow_html=True,
      )

  st.caption(
      "Academic note: Cluster labels represent descriptive behavioral"
      " patterns in the dataset and are not judgments of student ability."
  )