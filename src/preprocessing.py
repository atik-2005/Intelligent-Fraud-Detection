import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from src.data_loader import FEATURES


def validate_features(frame: pd.DataFrame, *, allow_extra: bool = False) -> pd.DataFrame:
    """Check prediction input shape and numeric values, returning ordered features."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Transaction input must be a pandas DataFrame.")
    missing = [feature for feature in FEATURES if feature not in frame.columns]
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")
    extra = [column for column in frame.columns if column not in FEATURES]
    if extra and not allow_extra:
        raise ValueError(f"Unexpected columns: {', '.join(map(str, extra))}")
    cleaned = frame.loc[:, FEATURES].copy()
    for column in FEATURES:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    if cleaned.isna().any().any():
        invalid = cleaned.columns[cleaned.isna().any()].tolist()
        raise ValueError(f"Features must contain finite numeric values: {', '.join(invalid)}")
    if not np.isfinite(cleaned.to_numpy(dtype=float)).all():
        raise ValueError("Features must contain finite numeric values.")
    return cleaned


def build_feature_transformer() -> ColumnTransformer:
    """Scale Time and Amount while leaving anonymous feature columns unchanged."""
    return ColumnTransformer(
        [("scale_raw", StandardScaler(), ["Time", "Amount"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
