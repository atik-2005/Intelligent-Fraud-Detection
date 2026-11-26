from collections.abc import Mapping

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(y_true, y_pred, y_probability) -> dict[str, object]:
    """Compute metrics and curve coordinates from held-out predictions."""
    from sklearn.metrics import precision_recall_curve, roc_curve

    labels = np.asarray(y_true)
    predictions = np.asarray(y_pred)
    probabilities = np.asarray(y_probability)
    if len(np.unique(labels)) < 2:
        raise ValueError("Evaluation requires both legitimate and fraud examples.")
    precision_curve, recall_curve, _ = precision_recall_curve(labels, probabilities)
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "roc_curve": {
            "fpr": false_positive_rate.tolist(),
            "tpr": true_positive_rate.tolist(),
        },
        "pr_curve": {
            "precision": precision_curve.tolist(),
            "recall": recall_curve.tolist(),
        },
    }


def select_best_model(results: Mapping[str, Mapping[str, object]]) -> str:
    """Prioritize PR-AUC and fraud recall rather than majority-class accuracy."""
    if not results:
        raise ValueError("No model evaluation results are available.")
    return max(
        results,
        key=lambda name: (
            results[name]["metrics"]["pr_auc"],
            results[name]["metrics"]["recall"],
            results[name]["metrics"]["f1"],
        ),
    )
