from pathlib import Path

import pandas as pd

from src.data_loader import FEATURES
from src.model_utils import load_model
from src.preprocessing import validate_features


def predict_transactions(
    transactions: pd.DataFrame,
    model=None,
    *,
    model_name: str | None = None,
    model_dir: str | Path | None = None,
) -> pd.DataFrame:
    features = validate_features(transactions, allow_extra=True)
    if features.empty:
        raise ValueError("Provide at least one transaction to predict.")
    if model is None:
        if model_dir is None:
            model, _, _ = load_model(model_name)
        else:
            model, _, _ = load_model(model_name, model_dir)
    probabilities = model.predict_proba(features)[:, 1]
    predictions = model.predict(features).astype(int)
    result = transactions.copy()
    result["fraud_probability"] = probabilities
    result["prediction"] = predictions
    result["classification"] = result["prediction"].map(
        {0: "Legitimate", 1: "Fraud"}
    )
    return result


def risk_level(probability: float) -> str:
    if probability >= 0.75:
        return "High Risk"
    if probability >= 0.35:
        return "Medium Risk"
    return "Low Risk"


def empty_transaction() -> dict[str, float]:
    return {feature: 0.0 for feature in FEATURES}
