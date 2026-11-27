from pathlib import Path
import plotly.express as px
import streamlit as st
from utils.data_loader import (
    CLUSTER_DESCRIPTIONS,
    FEATURE_LABELS,
    FEATURES,
    load_dataset,
    load_result_table,
)


def render(root: Path) -> None:
  st.markdown(
      '<div class="eyebrow">EXPLORATORY & CLUSTER ANALYTICS</div>',
      unsafe_allow_html=True,
  )
  st.title("Study Habits Dashboard")
  st.write(
      "Interactive visualizations computed directly from"
      " `cleaned_students_data.csv` and the K-Means clustering results."
  )

  try:
    df = load_dataset(root)
  except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the dataset: {exc}")
    return

  profiles_df = load_result_table(root, "cluster_profiles.csv")
  clustered_df = load_result_table(root, "students_with_clusters.csv")

  # 1. بطاقات النظرة العامة الستة (Overview Cards)
  st.markdown("### Dataset & Clustering Overview")
  r1_c1, r1_c2, r1_c3 = st.columns(3)
  r1_c1.metric("Total Student Records", f"{len(df):,}")
  r1_c2.metric("Selected Clustering Features", str(len(FEATURES)))
  num_clusters = len(profiles_df) if profiles_df is not None else 3
  r1_c3.metric("Detected Clusters (K)", str(num_clusters))

  r2_c1, r2_c2, r2_c3 = st.columns(3)
  r2_c1.metric(
      "Average Study Hours / Day", f"{df['study_hours_per_day'].mean():.2f} hrs"
  )
  r2_c2.metric(
      "Average Class Attendance", f"{df['class_attendance_percent'].mean():.2f}%"
  )
  r2_c3.metric(
      "Average Sleep Hours / Day", f"{df['sleep_hours'].mean():.2f} hrs"
  )

  # 2. توزيعات الخصائص السلوكية الأربع (Feature Distributions)
  st.markdown("### Behavioral Feature Distributions")
  col_left, col_right = st.columns(2)
  chart_configs = [
      ("study_hours_per_day", "#0284C7", col_left),
      ("class_attendance_percent", "#10B981", col_right),
      ("sleep_hours", "#0EA5E9", col_left),
      ("screen_time_hours", "#34D399", col_right),
  ]
  for feat, color, target_col in chart_configs:
    with target_col:
      fig = px.histogram(
          df,
          x=feat,
          nbins=30,
          marginal="box",
          title=f"Distribution of {FEATURE_LABELS[feat]}",
          labels={feat: FEATURE_LABELS[feat]},
          color_discrete_sequence=[color],
      )
      fig.update_layout(
          height=330,
          showlegend=False,
          margin=dict(l=15, r=15, t=40, b=15),
          paper_bgcolor="white",
          plot_bgcolor="#F8FAFC",
      )
      st.plotly_chart(fig, use_container_width=True)

  # 3. تحليل المجموعات المكتشفة (Cluster Size & Profiles)
  st.markdown("### Discovered Behavioral Clusters (K-Means, K=3)")
  if profiles_df is not None:
    if "cluster" not in profiles_df.columns:
      profiles_df = profiles_df.reset_index().rename(
          columns={"index": "cluster"}
      )
    profiles_df["Cluster Label"] = profiles_df["cluster"].apply(
        lambda c: CLUSTER_DESCRIPTIONS.get(int(c), {}).get(
            "title", f"Cluster {c}"
        )
    )

    c_size, c_table = st.columns([1.1, 1.4], gap="large")
    with c_size:
      fig_pie = px.pie(
          profiles_df,
          names="Cluster Label",
          values="size",
          hole=0.45,
          title="Student Distribution Across Clusters",
          color_discrete_sequence=["#64748B", "#0284C7", "#10B981"],
      )
      fig_pie.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=10))
      st.plotly_chart(fig_pie, use_container_width=True)

    with c_table:
      st.markdown("**Cluster Mean Profiles (Original Units)**")
      display_cols = ["cluster", "size"] + FEATURES
      if "GPA" in profiles_df.columns:
        display_cols.append("GPA")
      formatted_profiles = profiles_df[display_cols].copy()
      for col in FEATURES + (["GPA"] if "GPA" in profiles_df.columns else []):
        formatted_profiles[col] = formatted_profiles[col].round(2)
      st.dataframe(
          formatted_profiles, use_container_width=True, hide_index=True
      )
      st.caption(
          "Note: GPA is shown for post-clustering descriptive interpretation"
          " only; it was not used as an input to the clustering algorithm."
      )

    st.markdown("#### Cluster Feature Comparison")
    selected_compare_feat = st.selectbox(
        "Select a metric to compare across clusters:",
        options=FEATURES + (["GPA"] if "GPA" in profiles_df.columns else []),
        format_func=lambda x: FEATURE_LABELS.get(x, x),
    )
    fig_bar = px.bar(
        profiles_df,
        x="Cluster Label",
        y=selected_compare_feat,
        text=profiles_df[selected_compare_feat].round(2),
        color="Cluster Label",
        title=(
            f"Average {FEATURE_LABELS.get(selected_compare_feat, selected_compare_feat)} by"
            " Cluster"
        ),
        color_discrete_sequence=["#64748B", "#0284C7", "#10B981"],
    )
    fig_bar.update_traces(textposition="outside")
    fig_bar.update_layout(
        height=370, showlegend=False, margin=dict(l=15, r=15, t=45, b=15)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    if clustered_df is not None and "cluster" in clustered_df.columns:
      with st.expander(
          "Explore 2D Cluster Scatter Plot (Sampled 1,500 Students)"
      ):
        sc_x = st.selectbox(
            "X-axis feature",
            FEATURES,
            index=0,
            format_func=lambda x: FEATURE_LABELS[x],
            key="cl_x",
        )
        sc_y = st.selectbox(
            "Y-axis feature",
            [f for f in FEATURES if f != sc_x],
            index=0,
            format_func=lambda x: FEATURE_LABELS[x],
            key="cl_y",
        )
        sample_df = clustered_df.sample(
            min(1500, len(clustered_df)), random_state=42
        ).copy()
        sample_df["Cluster"] = sample_df["cluster"].astype(str)
        fig_sc = px.scatter(
            sample_df,
            x=sc_x,
            y=sc_y,
            color="Cluster",
            opacity=0.65,
            labels={sc_x: FEATURE_LABELS[sc_x], sc_y: FEATURE_LABELS[sc_y]},
            color_discrete_sequence=["#64748B", "#0284C7", "#10B981"],
        )
        fig_sc.update_layout(height=420, margin=dict(l=15, r=15, t=25, b=15))
        st.plotly_chart(fig_sc, use_container_width=True)
  else:
    st.info(
        "Place `cluster_profiles.csv` inside the `data/` folder to display"
        " cluster comparison charts."
    )

  # 4. مصفوفة الارتباط (Correlation Visualization)
  st.markdown("### Correlation Between Behavioral Features & GPA")
  corr_cols = FEATURES + (["GPA"] if "GPA" in df.columns else [])
  corr_matrix = df[corr_cols].corr().round(2)
  labels = [FEATURE_LABELS.get(c, c) for c in corr_cols]
  fig_corr = px.imshow(
      corr_matrix,
      x=labels,
      y=labels,
      text_auto=True,
      color_continuous_scale="PuBuGn",
      zmin=-1,
      zmax=1,
      aspect="auto",
  )
  fig_corr.update_layout(height=420, margin=dict(l=15, r=15, t=25, b=15))
  st.plotly_chart(fig_corr, use_container_width=True)