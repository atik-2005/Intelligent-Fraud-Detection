import pandas as pd

from src.data_loader import FEATURES
from src.eda import dataset_summary


def test_dataset_summary_reports_data_quality_and_features():
    row = {feature: 0.0 for feature in FEATURES}
    frame = pd.DataFrame([{**row, "Class": 0}, {**row, "Class": 1}])
    summary = dataset_summary(frame)
    assert summary["rows"] == 2
    assert summary["fraud_count"] == 1
    assert summary["duplicate_rows"] == 0
    assert summary["missing_values"] == 0
    assert "V1" in summary["feature_statistics"]
