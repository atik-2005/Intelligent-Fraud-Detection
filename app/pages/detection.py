import pandas as pd
import streamlit as st

from app.components.ui import data_or_message, model_or_message, page_header
from src.data_loader import FEATURES
from src.predict import predict_transactions, risk_level


def render() -> None:
    page_header(
        "Fraud detection",
        "Assess a transaction with the selected model and inspect its estimated fraud risk.",
    )
    st.markdown(
        """
        <div class="info-card"><h4>Important: anonymous demo features</h4>
        <p>V1–V28 are anonymous numeric feature fields in the synthetic demo workbook,
        not recognizable cardholder, merchant, or bank fields. Time is elapsed seconds and
        Amount is the demo transaction amount. Predictions are illustrative only and do not
        represent real-world fraud performance.</p></div>
        """,
        unsafe_allow_html=True,
    )
    model_data = model_or_message()
    if model_data is None:
        return
    model, model_name, _ = model_data
    sample_data = data_or_message()
    sample = None
    if sample_data is not None and not sample_data.empty:
        sample_option = st.selectbox(
            "Optional test input",
            ["Enter values manually", "Use a demo row from the dataset"],
        )
        if sample_option == "Use a real row from the dataset":
            row_number = st.number_input(
                "Dataset row (0-based)", min_value=0, max_value=len(sample_data) - 1, value=0
            )
            sample = sample_data.iloc[int(row_number)]

    st.caption(f"Active model: **{model_name}** · Inputs must match the model's training features.")
    with st.form("single_prediction"):
        time_col, amount_col = st.columns(2)
        default_time = float(sample["Time"]) if sample is not None else 0.0
        default_amount = float(sample["Amount"]) if sample is not None else 0.0
        time_value = time_col.number_input("Elapsed time (seconds)", value=default_time, format="%.4f")
        amount_value = amount_col.number_input("Transaction amount", min_value=0.0, value=default_amount, format="%.2f")
        with st.expander("Anonymous features V1–V28", expanded=False):
            st.caption("Use feature values from the synthetic demo dataset rather than guessing.")
            feature_cols = st.columns(4)
            component_values = {}
            for index, feature in enumerate(FEATURES[1:-1]):
                default = float(sample[feature]) if sample is not None else 0.0
                component_values[feature] = feature_cols[index % 4].number_input(
                    feature, value=default, format="%.6f", key=f"input_{feature}"
                )
        submitted = st.form_submit_button("Analyze transaction", use_container_width=True)
    if submitted:
        values = {"Time": time_value, **component_values, "Amount": amount_value}
        try:
            result = predict_transactions(pd.DataFrame([values]), model=model).iloc[0]
        except (ValueError, TypeError) as exc:
            st.error(f"Could not analyze transaction: {exc}")
            return
        probability = float(result["fraud_probability"])
        risk = risk_level(probability)
        is_fraud = int(result["prediction"]) == 1
        st.markdown("---")
        left, right = st.columns([1, 1])
        with left:
            color = "#f43f5e" if is_fraud else "#10b981"
            label = "Fraud signal" if is_fraud else "Legitimate signal"
            st.markdown(
                f'<div class="result-card"><div class="eyebrow">MODEL OUTPUT</div>'
                f'<h2 style="margin:.2rem 0;color:{color}">{label}</h2>'
                f'<p style="color:#94a3b8">Risk band: <strong>{risk}</strong></p>'
                f'<p style="color:#94a3b8">Model classification at its configured decision threshold.</p></div>',
                unsafe_allow_html=True,
            )
        with right:
            st.metric("Estimated fraud probability", f"{probability:.2%}")
            st.progress(probability)
            st.caption(
                "This is a model score, not a calibrated guarantee or a substitute for "
                "human review. Lowering a decision threshold can catch more fraud but "
                "typically increases false alerts."
            )
