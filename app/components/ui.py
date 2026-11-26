from pathlib import Path

import pandas as pd
import plotly.io as pio
import streamlit as st

from src.data_loader import load_dataset
from src.model_utils import load_model, load_registry


ROOT = Path(__file__).resolve().parents[2]
STYLE_PATH = ROOT / "app" / "styles" / "styles.css"


def apply_styles() -> None:
    css = STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    pio.templates["fraudguard"] = pio.templates["plotly_dark"]
    pio.templates["fraudguard"].layout.update(
        {
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
            "font": {"family": "Inter, sans-serif", "color": "#cbd5e1", "size": 12},
            "colorway": ["#8b5cf6", "#38bdf8", "#10b981", "#f43f5e", "#f59e0b"],
            "xaxis": {"gridcolor": "rgba(148,163,184,.12)", "zerolinecolor": "rgba(148,163,184,.18)"},
            "yaxis": {"gridcolor": "rgba(148,163,184,.12)", "zerolinecolor": "rgba(148,163,184,.18)"},
            "legend": {"bgcolor": "rgba(0,0,0,0)"},
            "margin": {"l": 18, "r": 18, "t": 36, "b": 18},
        }
    )


def page_header(title: str, subtitle: str, eyebrow: str = "FRAUDGUARD AI / INTELLIGENCE") -> None:
    st.markdown(
        f"""
        <div class="page-heading">
            <div class="eyebrow">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str, subtitle: str | None = None) -> None:
    st.markdown(
        f'<div class="section-title"><h3>{title}</h3>'
        f'<span>{subtitle or ""}</span></div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, detail: str, accent: str = "violet") -> None:
    st.markdown(
        f"""
        <div class="metric-card {accent}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Loading synthetic demo transactions…")
def get_dataset() -> pd.DataFrame:
    return load_dataset()


@st.cache_data(show_spinner=False, ttl=30)
def get_registry() -> dict:
    return load_registry()


@st.cache_resource(show_spinner="Loading trained model…", ttl=300)
def get_best_model():
    return load_model()


def data_or_message() -> pd.DataFrame | None:
    try:
        frame = get_dataset()
        st.caption("Dataset: **synthetic demo data** · analytics and any model results are illustrative, not real-world performance.")
        return frame
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        st.info(f"**Dataset unavailable.** {exc}")
        return None


def model_or_message():
    try:
        return get_best_model()
    except (FileNotFoundError, ValueError, OSError, ImportError) as exc:
        st.info(f"**No trained model available.** {exc}")
        return None
