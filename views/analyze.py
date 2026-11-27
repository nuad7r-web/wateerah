from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils.data_loader import FEATURE_LABELS, FEATURES, load_dataset
from utils.model_loader import load_model_artifacts
from utils.predictions import predict_user_cluster


def render(root: Path) -> None:
  st.markdown(
      '<div class="eyebrow">PERSONAL STUDY HABIT ANALYSIS</div>',
      unsafe_allow_html=True,
  )
  st.title("Analyze My Habits")
  st.write(
      "Enter your four daily behavioral metrics below to discover which"
      " student study pattern most closely matches your routine."
  )

  try:
    df = load_dataset(root)
  except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load dataset ranges: {exc}")
    return

  model_available = False
  artifacts = None
  try:
    artifacts = load_model_artifacts(root)
    model_available = True
  except FileNotFoundError as exc:
    st.warning(
        "**Model Integration Status — Awaiting Exported Artifacts:** "
        f"{exc}\n\n"
        "The input form below is fully configured with the exact 4 modeling"
        " features. "
        "Once `kmeans_model.joblib`, `scaler.joblib`, and"
        " `model_metadata.json` are placed in `models/`, "
        "real-time cluster prediction will activate automatically."
    )
  except Exception as exc:  # noqa: BLE001
    st.error(f"Error loading model artifacts: {exc}")

  user_inputs = {}
  with st.form("wateerah_habit_form"):
    st.markdown("#### Enter Your Daily Study Routine")
    col1, col2 = st.columns(2, gap="large")

    for idx, feature in enumerate(FEATURES):
      target_col = col1 if idx % 2 == 0 else col2
      min_val = float(df[feature].min())
      max_val = float(df[feature].max())
      median_val = float(df[feature].median())
      label = FEATURE_LABELS[feature]

      with target_col:
        if feature == "class_attendance_percent":
          user_inputs[feature] = st.slider(
              label,
              min_value=float(max(0.0, min_val)),
              max_value=float(min(100.0, max_val)),
              value=round(median_val, 1),
              step=0.5,
              help=f"Dataset range: {min_val:.1f}% – {max_val:.1f}%",
          )
        else:
          user_inputs[feature] = st.number_input(
              label,
              min_value=round(min_val, 2),
              max_value=round(max_val, 2),
              value=round(median_val, 2),
              step=0.1,
              format="%.2f",
              help=f"Dataset range: {min_val:.2f} – {max_val:.2f} hours",
          )

    submitted = st.form_submit_button(
        "Analyze My Habits", type="primary", use_container_width=True
    )

  if submitted:
    if not model_available or artifacts is None:
      st.info(
          "Your inputs were validated successfully, but live cluster"
          " assignment cannot run until the ML model files are added to the"
          " `models/` directory."
      )
      st.dataframe(
          pd.DataFrame([
              {"Feature": FEATURE_LABELS[k], "Your Input": v}
              for k, v in user_inputs.items()
          ]),
          use_container_width=True,
          hide_index=True,
      )
    else:
      try:
        result = predict_user_cluster(artifacts, user_inputs)
        st.success(f"Analysis Complete — Assigned to **Cluster {result['cluster_id']}**")
        st.markdown(f"### {result['title']}")
        st.write(result["summary"])

        cluster_stats = result.get("cluster_stats", {})
        if cluster_stats:
          st.markdown("#### Comparison: Your Habits vs. Cluster Average")
          comp_rows = []
          for feat in FEATURES:
            c_avg = float(cluster_stats.get(feat, 0.0))
            u_val = float(user_inputs[feat])
            comp_rows.append({
                "Behavioral Feature": FEATURE_LABELS[feat],
                "Your Input": round(u_val, 2),
                "Cluster Average": round(c_avg, 2),
                "Difference": round(u_val - c_avg, 2),
            })
          comp_df = pd.DataFrame(comp_rows)
          st.dataframe(comp_df, use_container_width=True, hide_index=True)

          hours_feats = [
              "study_hours_per_day",
              "sleep_hours",
              "screen_time_hours",
          ]
          fig = go.Figure(
              data=[
                  go.Bar(
                      name="Your Input",
                      x=[FEATURE_LABELS[f] for f in hours_feats],
                      y=[user_inputs[f] for f in hours_feats],
                      marker_color="#0284C7",
                  ),
                  go.Bar(
                      name=f"Cluster {result['cluster_id']} Average",
                      x=[FEATURE_LABELS[f] for f in hours_feats],
                      y=[
                          float(cluster_stats.get(f, 0.0)) for f in hours_feats
                      ],
                      marker_color="#10B981",
                  ),
              ]
          )
          fig.update_layout(
              barmode="group",
              title="Daily Hours Comparison (Your Routine vs. Cluster Average)",
              yaxis_title="Hours per Day",
              height=360,
          )
          st.plotly_chart(fig, use_container_width=True)
      except Exception as exc:  # noqa: BLE001
        st.error(f"Prediction failed: {exc}")