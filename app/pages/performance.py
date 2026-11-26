import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.ui import get_registry, page_header, section_title
from src.model_utils import load_model


def render() -> None:
    page_header(
        "Model performance",
        "Demo-only evaluation · these metrics do not represent real-world fraud detection performance.",
    )
    st.warning(
        "The active dataset is synthetic demo data. Any model metrics shown here describe "
        "only this workbook and must not be interpreted as real-world performance."
    )
    registry = get_registry()
    models = registry.get("models", {})
    if not models:
        st.info("No evaluation results yet. Train on the synthetic demo workbook with `python -m src.train`. Resulting metrics are demo-only and do not represent real-world fraud detection.")
        return

    best = registry.get("best_model", "Not selected")
    st.markdown(
        f'<div class="info-card"><h4>Selected model · {best}</h4>'
        f'<p>Selection prioritizes held-out PR-AUC, then fraud recall, then F1. '
        f'Accuracy alone is misleading for highly imbalanced fraud data. Test split: '
        f'{registry.get("test_rows", "unknown"):,} rows; seed {registry.get("seed", "unknown")}.</p></div>',
        unsafe_allow_html=True,
    )
    metric_rows = []
    for name, result in models.items():
        metrics = result["metrics"]
        metric_rows.append(
            {
                "Model": name,
                "PR-AUC": metrics["pr_auc"],
                "Recall": metrics["recall"],
                "Precision": metrics["precision"],
                "F1": metrics["f1"],
                "ROC-AUC": metrics["roc_auc"],
                "Accuracy": metrics["accuracy"],
            }
        )
    st.dataframe(
        pd.DataFrame(metric_rows).style.format(
            {metric: "{:.4f}" for metric in metric_rows[0] if metric != "Model"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    section_title("Model comparison", "Held-out test metrics")
    comparison = pd.DataFrame(metric_rows).melt(
        id_vars="Model", var_name="Metric", value_name="Score"
    )
    chart = px.bar(
        comparison,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_sequence=["#8b5cf6", "#38bdf8", "#10b981", "#f43f5e", "#f59e0b", "#94a3b8"],
    )
    chart.update_layout(template="fraudguard", height=370, yaxis_range=[0, 1.02], legend_title_text="")
    st.plotly_chart(chart, use_container_width=True)

    chosen = st.selectbox("Inspect curves and diagnostics", list(models), index=list(models).index(best))
    result = models[chosen]
    metrics = result["metrics"]
    left, right = st.columns(2)
    with left:
        section_title("ROC curve", f"ROC-AUC {metrics['roc_auc']:.4f}")
        roc = metrics["roc_curve"]
        chart = go.Figure()
        chart.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=chosen, line={"color": "#8b5cf6", "width": 3}))
        chart.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line={"color": "#64748b", "dash": "dash"}))
        chart.update_layout(template="fraudguard", height=320, xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(chart, use_container_width=True)
    with right:
        section_title("Precision–Recall curve", f"Average precision {metrics['pr_auc']:.4f}")
        pr = metrics["pr_curve"]
        chart = go.Figure(
            go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines", name=chosen, line={"color": "#38bdf8", "width": 3})
        )
        chart.update_layout(template="fraudguard", height=320, xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(chart, use_container_width=True)

    left, right = st.columns(2)
    with left:
        section_title("Confusion matrix", "Rows: actual · columns: predicted")
        matrix = np.asarray(metrics["confusion_matrix"])
        chart = go.Figure(
            go.Heatmap(
                z=matrix,
                x=["Predicted legitimate", "Predicted fraud"],
                y=["Actual legitimate", "Actual fraud"],
                colorscale=[[0, "#151a27"], [.5, "#4c1d95"], [1, "#8b5cf6"]],
                text=matrix,
                texttemplate="%{text:,}",
                hovertemplate="%{y}<br>%{x}: %{z:,}<extra></extra>",
            )
        )
        chart.update_layout(template="fraudguard", height=330)
        st.plotly_chart(chart, use_container_width=True)
    with right:
        section_title("Feature influence", "Global model importance, not a transaction-level explanation")
        try:
            model, _, _ = load_model(chosen)
            estimator = model.named_steps["model"]
            preprocessor = model.named_steps["preprocess"]
            names = preprocessor.get_feature_names_out()
            if hasattr(estimator, "feature_importances_"):
                importance = estimator.feature_importances_
            elif hasattr(estimator, "coef_"):
                importance = np.abs(estimator.coef_[0])
            else:
                raise ValueError("This estimator does not expose built-in feature importance.")
            top = pd.DataFrame(
                {"Feature": names, "Importance": importance}
            ).nlargest(12, "Importance").sort_values("Importance")
            chart = px.bar(top, x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#8b5cf6"])
            chart.update_layout(template="fraudguard", height=330)
            st.plotly_chart(chart, use_container_width=True)
        except (FileNotFoundError, KeyError, ValueError, AttributeError) as exc:
            st.warning(f"Feature importance is unavailable: {exc}")

    st.markdown(
        """
        <div class="info-card"><h4>Operational trade-off</h4>
        <p>False negatives are fraudulent transactions predicted as legitimate; false positives are
        legitimate transactions flagged for review. Increasing recall can reduce missed fraud, but
        usually sends more legitimate activity to manual review. Thresholds should be chosen using
        validation data, investigation capacity, and the cost of each error—not accuracy alone.</p></div>
        """,
        unsafe_allow_html=True,
    )
