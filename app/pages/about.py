import streamlit as st

from app.components.ui import page_header


def render() -> None:
    page_header(
        "About FraudGuard AI",
        "An end-to-end, reproducible fraud detection workflow built for transparent review.",
        eyebrow="FRAUDGUARD AI / PROJECT",
    )
    st.markdown(
        """
        <div class="info-card"><h4>Problem</h4><p>Card fraud is rare relative to legitimate activity.
        A model can therefore appear accurate by predicting the majority class while missing fraud.
        FraudGuard compares models using precision-recall metrics and makes the false-positive /
        false-negative trade-off visible.</p></div>
        <div class="info-card"><h4>Synthetic demo dataset</h4><p>The app reads
        <code>data/creditcard_demo.xlsx</code>. Its records are synthetic demo data, not the
        original Kaggle dataset. All displayed statistics and any metrics trained on this
        workbook describe only the demo and do not represent real-world fraud performance.
        V1–V28 are anonymous numeric feature fields; they are not customer or merchant
        attributes, and their generation details are not provided here.</p></div>
        <div class="info-card"><h4>Leakage-aware training</h4><p>A stratified holdout split is created
        before model fitting. Scaling and SMOTE are part of an imbalanced-learn pipeline, so each
        cross-validation fold learns its preprocessing and synthetic minority examples only from
        that fold's training partition. Final metrics use the untouched held-out split.</p></div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Stack")
    st.write("Python · pandas · scikit-learn · imbalanced-learn · XGBoost · Streamlit · Plotly · pytest")
    st.markdown("### Models")
    st.write("Logistic Regression · Decision Tree · Random Forest · XGBoost")
    st.caption("Model scores can encode demo-specific patterns and are not calibrated probabilities unless separately calibrated.")
