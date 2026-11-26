from pathlib import Path
import zipfile

import pandas as pd

TARGET = "Class"
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
REQUIRED_COLUMNS = [*FEATURES, TARGET]


def resolve_data_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    return Path(__file__).resolve().parents[1] / "data" / "creditcard_demo.xlsx"


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the synthetic demo workbook and validate its transaction schema."""
    data_path = resolve_data_path(path)
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Demo dataset not found at {data_path}. Place creditcard_demo.xlsx in data/."
        )
    try:
        frame = pd.read_excel(data_path)
    except ImportError as exc:
        raise RuntimeError(
            "Excel support requires openpyxl. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Unable to read Excel dataset at {data_path}: {exc}") from exc

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Dataset contains no transaction rows.")
    try:
        frame[TARGET] = pd.to_numeric(frame[TARGET], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Dataset Class column must contain numeric labels 0 or 1.") from exc
    if not frame[TARGET].isin([0, 1]).all():
        raise ValueError("Dataset Class column must contain only 0 (legitimate) and 1 (fraud).")
    return frame.loc[:, REQUIRED_COLUMNS]


def dataset_status(path: str | Path | None = None) -> dict[str, object]:
    data_path = resolve_data_path(path)
    return {
        "available": data_path.is_file(),
        "path": str(data_path),
        "label": "Synthetic demo data",
        "size_bytes": data_path.stat().st_size if data_path.is_file() else None,
    }
