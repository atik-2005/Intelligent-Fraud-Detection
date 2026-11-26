import pandas as pd
import streamlit as st

from app.components.ui import model_or_message, page_header, section_title
from src.data_loader import FEATURES
from src.predict import predict_transactions, risk_level


def render() -> None:
    page_header(
        "Batch prediction",
        "Score a transaction file in one pass and download predictions for review.",
    )
    st.markdown(
        '<div class="info-card"><h4>CSV schema</h4><p>Include one column for each required '
        'feature: Time, V1–V28, and Amount. Additional columns are retained in the output. '
        'Class is optional and is never used to generate predictions.</p></div>',
        unsafe_allow_html=True,
    )
    model_data = model_or_message()
    if model_data is None:
        return
    model, model_name, _ = model_data
    upload = st.file_uploader("Choose a CSV file", type=["csv"], help="Required features must match the FraudGuard demo workbook schema.")
    if upload is None:
        return
    try:
        uploaded = pd.read_csv(upload)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        return
    missing = [feature for feature in FEATURES if feature not in uploaded.columns]
    if missing:
        st.error(f"Missing required feature columns: {', '.join(missing)}")
        return
    if uploaded.empty:
        st.error("The uploaded CSV contains no transaction rows.")
        return
    if len(uploaded) > 250_000:
        st.error("This upload exceeds the 250,000-row interactive limit. Split it into smaller CSV files.")
        return
    section_title("Input preview", f"{len(uploaded):,} transactions · model {model_name}")
    st.dataframe(uploaded.head(8), use_container_width=True, hide_index=True)
    if st.button("Score transactions", type="primary"):
        try:
            with st.spinner("Scoring transactions…"):
                result = predict_transactions(uploaded, model=model)
            result["risk_level"] = result["fraud_probability"].map(risk_level)
        except (ValueError, TypeError) as exc:
            st.error(f"CSV validation or prediction failed: {exc}")
            return
        fraud = int(result["prediction"].sum())
        columns = st.columns(3)
        columns[0].metric("Scored", f"{len(result):,}")
        columns[1].metric("Flagged as fraud", f"{fraud:,}")
        columns[2].metric("Fraud share", f"{fraud / len(result):.2%}")
        st.dataframe(result.head(100), use_container_width=True, hide_index=True)
        st.download_button(
            "Download predictions CSV",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="fraudguard_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )
