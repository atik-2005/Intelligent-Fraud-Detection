import pandas as pd
import pytest

from src.data_loader import FEATURES
from src.preprocessing import build_feature_transformer, validate_features


def valid_frame():
    return pd.DataFrame([{feature: 0.0 for feature in FEATURES}])


def test_validate_features_orders_columns_and_allows_extras():
    frame = valid_frame().assign(metadata="ignored")
    result = validate_features(frame, allow_extra=True)
    assert result.columns.tolist() == FEATURES


def test_validate_features_reports_missing_columns():
    with pytest.raises(ValueError, match="Missing required features"):
        validate_features(pd.DataFrame({"Amount": [1.0]}))


def test_validate_features_rejects_non_numeric_and_infinite_values():
    frame = valid_frame()
    frame["V1"] = ["not-a-number"]
    with pytest.raises(ValueError, match="finite numeric"):
        validate_features(frame)
    frame["V1"] = [float("inf")]
    with pytest.raises(ValueError, match="finite numeric"):
        validate_features(frame)


def test_feature_transformer_scales_raw_features_only():
    frame = pd.DataFrame(
        [
            {**{feature: 0.0 for feature in FEATURES}, "Time": 0.0, "Amount": 0.0},
            {**{feature: 0.0 for feature in FEATURES}, "Time": 10.0, "Amount": 20.0},
        ]
    )
    transformed = build_feature_transformer().fit_transform(frame)
    assert transformed.shape == (2, len(FEATURES))
    assert transformed[0, 0] == pytest.approx(-1.0)
    assert transformed[0, 1] == pytest.approx(-1.0)
