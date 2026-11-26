import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.ui import (
    data_or_message,
    get_registry,
    metric_card,
    model_or_message,
    page_header,
    section_title,
)
from src.data_loader import FEATURES
from src.predict import predict_transactions, risk_level


def render() -> None:
    page_header(
        "Transaction overview",
        "Synthetic demo dataset · transaction activity, observed labels, and model signals.",
    )
    frame = data_or_message()
    if frame is None:
        return
    fraud_count = int((frame["Class"] == 1).sum())
    legitimate_count = int((frame["Class"] == 0).sum())
    fraud_rate = fraud_count / len(frame) if len(frame) else 0
    columns = st.columns(4)
    with columns[0]:
        metric_card("Total transactions", f"{len(frame):,}", "Rows in the loaded dataset", "violet")
    with columns[1]:
        metric_card("Fraud transactions", f"{fraud_count:,}", "Confirmed Class = 1", "rose")
    with columns[2]:
        metric_card("Legitimate", f"{legitimate_count:,}", "Confirmed Class = 0", "green")
    with columns[3]:
        metric_card("Fraud prevalence", f"{fraud_rate:.3%}", "Share of all transactions", "cyan")

    left, right = st.columns([1, 1.5])
    with left:
        section_title("Transaction mix", "Observed labels in the demo workbook")
        chart = go.Figure(
            go.Pie(
                labels=["Legitimate", "Fraud"],
                values=[legitimate_count, fraud_count],
                hole=0.72,
                marker={"colors": ["#38bdf8", "#f43f5e"], "line": {"color": "#151a27", "width": 4}},
                textinfo="label+percent",
                hovertemplate="%{label}: %{value:,}<extra></extra>",
            )
        )
        chart.update_layout(template="fraudguard", height=330, showlegend=False)
        st.plotly_chart(chart, use_container_width=True)
    with right:
        section_title("Fraud activity over time", "Hourly counts from the dataset time axis")
        hourly = frame.assign(hour=(frame["Time"] // 3600).astype(int)).groupby(
            ["hour", "Class"], as_index=False
        ).size()
        hourly["Class"] = hourly["Class"].map({0: "Legitimate", 1: "Fraud"})
        chart = px.line(
            hourly,
            x="hour",
            y="size",
            color="Class",
            markers=False,
            color_discrete_map={"Legitimate": "#38bdf8", "Fraud": "#f43f5e"},
            labels={"hour": "Elapsed hour", "size": "Transactions", "Class": "Label"},
        )
        chart.update_layout(template="fraudguard", height=330, legend_title_text="")
        st.plotly_chart(chart, use_container_width=True)

    left, right = st.columns(2)
    with left:
        section_title("Transaction amount distribution", "Log-scale count highlights the long tail")
        chart = px.histogram(
            frame,
            x="Amount",
            color=frame["Class"].map({0: "Legitimate", 1: "Fraud"}),
            nbins=65,
            opacity=0.8,
            barmode="overlay",
            color_discrete_map={"Legitimate": "#38bdf8", "Fraud": "#f43f5e"},
            labels={"color": "Label", "Amount": "Amount", "count": "Transactions"},
        )
        chart.update_yaxes(type="log")
        chart.update_layout(template="fraudguard", height=320, legend_title_text="")
        st.plotly_chart(chart, use_container_width=True)
    with right:
        section_title("Model risk distribution", "Risk bands on a reproducible 10,000-row sample")
        loaded = model_or_message()
        if loaded is not None:
            model, model_name, _ = loaded
            sample = frame.sample(min(10_000, len(frame)), random_state=42)
            predicted = predict_transactions(sample[FEATURES], model=model)
            predicted["risk"] = predicted["fraud_probability"].map(risk_level)
            risk_counts = (
                predicted["risk"]
                .value_counts()
                .reindex(["Low Risk", "Medium Risk", "High Risk"], fill_value=0)
                .rename_axis("Risk level")
                .reset_index(name="Transactions")
            )
            chart = px.bar(
                risk_counts,
                x="Risk level",
                y="Transactions",
                color="Risk level",
                color_discrete_map={
                    "Low Risk": "#10b981",
                    "Medium Risk": "#f59e0b",
                    "High Risk": "#f43f5e",
                },
            )
            chart.update_layout(template="fraudguard", height=320, showlegend=False)
            st.plotly_chart(chart, use_container_width=True)
            registry = get_registry()
            score = registry.get("models", {}).get(model_name, {}).get("metrics", {}).get("pr_auc")
            st.caption(
                f"Classifier: {model_name}"
                + (f" · held-out PR-AUC {score:.3f}" if score is not None else "")
            )
        else:
            st.caption("Train a model to see predicted risk bands.")

    section_title("Latest dataset records", "Most recent transactions by elapsed time")
    recent = frame.sort_values("Time", ascending=False).head(8).copy()
    recent["Status"] = recent["Class"].map({0: "Legitimate", 1: "Fraud"})
    recent["Amount"] = recent["Amount"].map(lambda value: f"${value:,.2f}")
    st.dataframe(
        recent[["Time", "Amount", "Status", *FEATURES[1:4]]],
        use_container_width=True,
        hide_index=True,
    )
