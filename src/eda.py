import pandas as pd

from src.data_loader import FEATURES, TARGET


def dataset_summary(frame: pd.DataFrame) -> dict[str, object]:
    counts = frame[TARGET].value_counts().to_dict()
    feature_statistics = {}
    for feature in FEATURES:
        statistics = frame[feature].describe()
        feature_statistics[feature] = {
            key: (None if pd.isna(value) else float(value))
            for key, value in statistics.items()
        }
    return {
        "rows": int(len(frame)),
        "fraud_count": int(counts.get(1, 0)),
        "legitimate_count": int(counts.get(0, 0)),
        "missing_values": int(frame.isna().sum().sum()),
        "missing_by_column": {
            column: int(count)
            for column, count in frame.isna().sum().items()
            if count > 0
        },
        "duplicate_rows": int(frame.duplicated().sum()),
        "feature_columns": FEATURES,
        "feature_statistics": feature_statistics,
        "class_balance": {str(key): int(value) for key, value in counts.items()},
    }
