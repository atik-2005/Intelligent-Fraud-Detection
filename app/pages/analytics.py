import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.ui import data_or_message, model_or_message, page_header, section_title
from src.data_loader import FEATURES
from src.predict import predict_transactions, risk_level


def render() -> None:
    page_header(
        "Analytics & insights",
        "Synthetic demo data · explore class balance, transaction patterns, and model-generated scores.",
    )
    frame = data_or_message()
    if frame is None:
        return
    plot_frame = frame.sample(min(30_000, len(frame)), random_state=42).copy()
    plot_frame["Label"] = plot_frame["Class"].map({0: "Legitimate", 1: "Fraud"})
    left, right = st.columns(2)
    with left:
        section_title("Class distribution", "Source labels")
        counts = frame["Class"].value_counts().reindex([0, 1], fill_value=0)
        chart = px.pie(
            names=["Legitimate", "Fraud"],
            values=[int(counts.loc[0]), int(counts.loc[1])],
            hole=.68,
            color_discrete_sequence=["#38bdf8", "#f43f5e"],
        )
        chart.update_layout(template="fraudguard", height=330)
        st.plotly_chart(chart, use_container_width=True)
    with right:
        section_title("Amount profile", "Sampled rows · log count axis")
        chart = px.histogram(
            plot_frame,
            x="Amount",
            color="Label",
            nbins=60,
            barmode="overlay",
            opacity=.78,
            color_discrete_map={"Legitimate": "#38bdf8", "Fraud": "#f43f5e"},
        )
        chart.update_yaxes(type="log")
        chart.update_layout(template="fraudguard", height=330, legend_title_text="")
        st.plotly_chart(chart, use_container_width=True)

    left, right = st.columns(2)
    with left:
        section_title("Transaction time", "Fraud and legitimate activity by elapsed hour")
        time_data = frame.assign(hour=(frame["Time"] // 3600).astype(int)).groupby(
            ["hour", "Class"], as_index=False
        ).size()
        time_data["Label"] = time_data["Class"].map({0: "Legitimate", 1: "Fraud"})
        chart = px.area(
            time_data,
            x="hour",
            y="size",
            color="Label",
            color_discrete_map={"Legitimate": "#38bdf8", "Fraud": "#f43f5e"},
            labels={"hour": "Elapsed hour", "size": "Transactions"},
        )
        chart.update_layout(template="fraudguard", height=330, legend_title_text="")
        st.plotly_chart(chart, use_container_width=True)
    with right:
        section_title("Feature correlation", "Pearson correlation on a reproducible sample")
        correlation = plot_frame[FEATURES[:8] + ["Class"]].corr(numeric_only=True)
        chart = go.Figure(
            go.Heatmap(
                z=correlation.values,
                x=correlation.columns,
                y=correlation.index,
                zmin=-1,
                zmax=1,
                colorscale=[[0, "#38bdf8"], [.5, "#151a27"], [1, "#f43f5e"]],
                hovertemplate="%{y} / %{x}: %{z:.3f}<extra></extra>",
            )
        )
        chart.update_layout(template="fraudguard", height=380)
        st.plotly_chart(chart, use_container_width=True)

    section_title("Predicted risk bands", "Model scores on a deterministic dataset sample")
    loaded = model_or_message()
    if loaded is not None:
        model, _, _ = loaded
        predicted = predict_transactions(plot_frame[FEATURES], model=model)
        predicted["Risk level"] = predicted["fraud_probability"].map(risk_level)
        risk_distribution = predicted.groupby(["Risk level", "Class"], as_index=False).size()
        risk_distribution["Label"] = risk_distribution["Class"].map({0: "Legitimate", 1: "Fraud"})
        chart = px.bar(
            risk_distribution,
            x="Risk level",
            y="size",
            color="Label",
            barmode="group",
            category_orders={"Risk level": ["Low Risk", "Medium Risk", "High Risk"]},
            color_discrete_map={"Legitimate": "#38bdf8", "Fraud": "#f43f5e"},
            labels={"size": "Transactions"},
        )
        chart.update_layout(template="fraudguard", height=330, legend_title_text="")
        st.plotly_chart(chart, use_container_width=True)
