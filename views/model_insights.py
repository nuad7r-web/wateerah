from pathlib import Path
import plotly.express as px
import streamlit as st
from utils.data_loader import load_result_table


def render(root: Path) -> None:
  st.markdown(
      '<div class="eyebrow">MACHINE LEARNING EVALUATION</div>',
      unsafe_allow_html=True,
  )
  st.title("Model Insights & Algorithm Comparison")
  st.write(
      "Comparison of the three unsupervised clustering algorithms evaluated on"
      " the student dataset using internal validation metrics."
  )

  c1, c2, c3 = st.columns(3, gap="medium")
  with c1:
    st.markdown(
        """
            <div class="info-card">
                <div class="card-number">SELECTED FOR DEPLOYMENT</div>
                <h4>K-Means Clustering</h4>
                <p>Partitions students into K spherical clusters by minimizing within-cluster variance (inertia). Supports fast centroid-based prediction for new student profiles.</p>
            </div>
            """,
        unsafe_allow_html=True,
    )
  with c2:
    st.markdown(
        """
            <div class="info-card">
                <div class="card-number">TRAINING COMPARISON</div>
                <h4>Hierarchical (Ward)</h4>
                <p>Builds nested clusters bottom-up by minimizing variance merges. Used for structural comparison on training data; lacks a native <code>predict()</code> method for unseen data.</p>
            </div>
            """,
        unsafe_allow_html=True,
    )
  with c3:
    st.markdown(
        """
            <div class="info-card">
                <div class="card-number">PROBABILISTIC COMPARISON</div>
                <h4>Gaussian Mixture (GMM)</h4>
                <p>Models data as a mixture of Gaussian distributions using Expectation-Maximization. Evaluated on training and validation sets alongside K-Means.</p>
            </div>
            """,
        unsafe_allow_html=True,
    )

  st.markdown("<br>", unsafe_allow_html=True)

  train_df = load_result_table(root, "training_comparison.csv")
  val_df = load_result_table(root, "validation_comparison.csv")
  test_df = load_result_table(root, "test_results.csv")
  k_sel_df = load_result_table(root, "k_selection.csv")

  st.markdown("### Experimental Evaluation Results (K = 3)")
  t_col, v_col = st.columns([1.3, 1.0], gap="large")
  with t_col:
    st.markdown("**Training Set Comparison (6,000 Records)**")
    if train_df is not None:
      st.dataframe(train_df.round(4), use_container_width=True, hide_index=True)
    else:
      st.info("`training_comparison.csv` not found in `data/`.")

  with v_col:
    st.markdown("**Validation Set Comparison (2,000 Records)**")
    if val_df is not None:
      st.dataframe(val_df.round(4), use_container_width=True, hide_index=True)
    else:
      st.info("`validation_comparison.csv` not found in `data/`.")

    st.markdown("**Final Held-Out Test Set (2,000 Records)**")
    if test_df is not None:
      st.dataframe(test_df.round(4), use_container_width=True, hide_index=True)
    else:
      st.info("`test_results.csv` not found in `data/`.")

  with st.expander(
      "How to Interpret Unsupervised Clustering Metrics", expanded=False
  ):
    st.markdown("""
            - **Silhouette Score (`-1` to `+1`, Higher is Better):** Measures how similar a student is to their own cluster compared to neighboring clusters.
            - **Davies–Bouldin Index (`>= 0`, Lower is Better):** Measures the average similarity between each cluster and its most similar cluster; lower values indicate better separation.
            - **Calinski–Harabasz Index (Higher is Better):** Ratio of between-cluster dispersion to within-cluster dispersion.
            - **Note:** Supervised metrics (accuracy, precision, recall, confusion matrix) are not applicable because this is an unsupervised clustering task without ground-truth labels.
            """)

  st.markdown("### Cluster Number Selection (Elbow & Silhouette Analysis)")
  st.warning(
      "**Methodological Transparency Note (K=2 vs. K=3):** Across K = 2 to 8"
      " on the validation set, **K = 2** achieved the highest Silhouette Score"
      " (`0.2764`), whereas **K = 3** achieved `0.2228`. In the current"
      " modeling script, `best_k = 3` was explicitly chosen to capture three"
      " distinct behavioral sub-patterns rather than a binary split. Both"
      " results are reported transparently for academic review."
  )

  if k_sel_df is not None:
    el_col, sil_col = st.columns(2)
    with el_col:
      fig_elbow = px.line(
          k_sel_df,
          x="K",
          y="Training inertia",
          markers=True,
          title="Elbow Method (Training Inertia vs. K)",
      )
      fig_elbow.update_traces(line_color="#0284C7", marker_size=8)
      fig_elbow.update_layout(height=340)
      st.plotly_chart(fig_elbow, use_container_width=True)

    with sil_col:
      fig_sil = px.line(
          k_sel_df,
          x="K",
          y="Validation silhouette",
          markers=True,
          title="Validation Silhouette Score vs. K",
      )
      fig_sil.update_traces(line_color="#10B981", marker_size=8)
      fig_sil.update_layout(height=340)
      st.plotly_chart(fig_sil, use_container_width=True)