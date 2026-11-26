import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import FEATURES
from src.model_utils import load_model
from src.predict import predict_transactions, risk_level


def fitted_model():
    values = np.zeros((8, len(FEATURES)))
    values[:, -1] = [1, 2, 3, 4, 50, 60, 70, 80]
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
    return model.fit(values, labels)


def test_load_model_reads_registered_artifact(tmp_path):
    joblib.dump(fitted_model(), tmp_path / "logistic.joblib")
    (tmp_path / "registry.json").write_text(
        json.dumps(
            {
                "best_model": "Logistic Regression",
                "models": {
                    "Logistic Regression": {"artifact": "logistic.joblib", "metrics": {}}
                },
            }
        ),
        encoding="utf-8",
    )
    model, name, entry = load_model(model_dir=tmp_path)
    assert name == "Logistic Regression"
    assert entry["artifact"] == "logistic.joblib"
    assert model is not None


def test_load_model_fails_explicitly_when_not_trained(tmp_path):
    with pytest.raises(FileNotFoundError, match="No trained model"):
        load_model(model_dir=tmp_path)


def test_single_and_batch_prediction_outputs_probability_and_label():
    model = fitted_model()
    transactions = pd.DataFrame(np.zeros((2, len(FEATURES))), columns=FEATURES)
    transactions["Amount"] = [5.0, 75.0]
    result = predict_transactions(transactions, model=model)
    assert len(result) == 2
    assert result["fraud_probability"].between(0, 1).all()
    assert set(result["classification"]) <= {"Fraud", "Legitimate"}
    assert result["prediction"].isin([0, 1]).all()


def test_empty_batch_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        predict_transactions(pd.DataFrame(columns=FEATURES), model=fitted_model())


def test_invalid_csv_missing_features_is_rejected(tmp_path):
    invalid_csv = tmp_path / "bad.csv"
    pd.DataFrame({"Time": [1], "Amount": [10]}).to_csv(invalid_csv, index=False)
    uploaded = pd.read_csv(invalid_csv)
    with pytest.raises(ValueError, match="Missing required features"):
        predict_transactions(uploaded, model=fitted_model())


@pytest.mark.parametrize(
    ("probability", "expected"),
    [(0.1, "Low Risk"), (0.5, "Medium Risk"), (0.9, "High Risk")],
)
def test_risk_level(probability, expected):
    assert risk_level(probability) == expected
