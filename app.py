from pathlib import Path
from components.layout import apply_custom_css, render_sidebar_brand
import streamlit as st
from views import about, analyze, dashboard, home, model_insights

st.set_page_config(
    page_title="وتيرة | Wateerah — Study Habits Analysis",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
apply_custom_css(ROOT / "assets" / "styles.css")

render_sidebar_brand()

NAV_OPTIONS = [
    "Home",
    "Dashboard",
    "Analyze My Habits",
    "Model Insights",
    "About",
]

if "nav_page" not in st.session_state:
  st.session_state["nav_page"] = "Home"

selected_page = st.sidebar.radio(
    "NAVIGATION",
    NAV_OPTIONS,
    index=NAV_OPTIONS.index(st.session_state["nav_page"]),
    label_visibility="visible",
)
st.session_state["nav_page"] = selected_page

st.sidebar.markdown("---")
st.sidebar.caption("CSC 418 · Machine Learning Project")
st.sidebar.caption("Unsupervised Study Habits Analysis")

if selected_page == "Home":
  home.render(ROOT)
elif selected_page == "Dashboard":
  dashboard.render(ROOT)
elif selected_page == "Analyze My Habits":
  analyze.render(ROOT)
elif selected_page == "Model Insights":
    model_insights.render(ROOT)
else:
  about.render(ROOT)
