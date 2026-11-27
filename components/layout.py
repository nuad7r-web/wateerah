from pathlib import Path
import streamlit as st


def apply_custom_css(css_path: Path) -> None:
  """قراءة وتطبيق ملف التنسيقات CSS المخصص على الواجهة."""
  if css_path.exists():
    css_text = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def render_sidebar_brand() -> None:
  """عرض شعار وهوية تطبيق وتيرة | Wateerah في أعلى القائمة الجانبية."""
  st.sidebar.markdown(
      """
        <div class="sidebar-brand">
            <div class="brand-mark">و</div>
            <div>
                <div class="brand-title">وتيرة | Wateerah</div>
                <div class="brand-subtitle">DISCOVER YOUR STUDY PATTERN</div>
            </div>
        </div>
        """,
      unsafe_allow_html=True,
  )