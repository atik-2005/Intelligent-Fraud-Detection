from pathlib import Path

import streamlit as st

from app.components.ui import apply_styles
from app.pages import about, analytics, batch, detection, explorer, overview, performance
from src.data_loader import dataset_status
from src.model_utils import load_registry


PAGES = {
    "Overview": overview.render,
    "Fraud Detection": detection.render,
    "Transaction Explorer": explorer.render,
    "Analytics & Insights": analytics.render,
    "Model Performance": performance.render,
    "Batch Prediction": batch.render,
    "About Project": about.render,
}


def main() -> None:
    st.set_page_config(
        page_title="FraudGuard AI | Fraud Intelligence",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_styles()
    data = dataset_status()
    registry = load_registry()
    best_model = registry.get("best_model")
    artifact_exists = False
    if best_model:
        artifact = registry.get("models", {}).get(best_model, {}).get("artifact")
        artifact_exists = bool(artifact and (Path(__file__).resolve().parents[1] / "models" / artifact).is_file())

    with st.sidebar:
        st.markdown(
            '<div class="brand-lockup"><div class="brand-mark">✦</div>'
            '<div><div class="brand-name">FraudGuard AI</div>'
            '<div class="brand-sub">FINANCIAL INTELLIGENCE</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("##### WORKSPACE")
        selected = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
        st.markdown(
            f'<div class="sidebar-status"><div class="status-row"><span>Model</span>'
            f'<span class="status-pill{" " if artifact_exists else " off"}">'
            f'{"READY" if artifact_exists else "SETUP"}</span></div>'
            f'<div class="status-row"><span>Dataset</span><span class="status-pill{" " if data["available"] else " off"}">'
            f'{"DEMO FILE" if data["available"] else "MISSING"}</span></div>'
            f'<div class="status-row"><span>Active model</span><span>{best_model or "—"}</span></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sidebar-foot">FraudGuard AI · v1.0.0<br>Synthetic demo dataset<br>Not for production decisions</div>', unsafe_allow_html=True)
    PAGES[selected]()


if __name__ == "__main__":
    main()
