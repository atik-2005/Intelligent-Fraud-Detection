import pandas as pd
import pytest

from src.data_loader import FEATURES, REQUIRED_COLUMNS, dataset_status, load_dataset


def valid_workbook_frame():
    return pd.DataFrame(
        [
            {**{feature: 0.0 for feature in FEATURES}, "Class": 0},
            {**{feature: 1.0 for feature in FEATURES}, "Class": 1},
        ]
    )


def test_default_loader_reads_provided_demo_excel_dataset():
    frame = load_dataset()
    assert frame.columns.tolist() == REQUIRED_COLUMNS
    assert len(frame) == 2000
    assert frame["Class"].value_counts().to_dict() == {0: 1960, 1: 40}
    assert dataset_status()["label"] == "Synthetic demo data"


def test_loader_reports_missing_workbook(tmp_path):
    with pytest.raises(FileNotFoundError, match="creditcard_demo.xlsx"):
        load_dataset(tmp_path / "missing.xlsx")


def test_loader_reports_invalid_excel_file(tmp_path):
    invalid_file = tmp_path / "invalid.xlsx"
    invalid_file.write_text("not an Excel workbook", encoding="utf-8")
    with pytest.raises(ValueError, match="Unable to read Excel dataset"):
        load_dataset(invalid_file)


def test_loader_reports_missing_required_columns(tmp_path):
    path = tmp_path / "missing-columns.xlsx"
    pd.DataFrame({"Time": [1], "Amount": [2], "Class": [0]}).to_excel(
        path, index=False
    )
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path)


def test_loader_rejects_non_binary_class_values(tmp_path):
    frame = valid_workbook_frame()
    frame.loc[0, "Class"] = 2
    path = tmp_path / "bad-class.xlsx"
    frame.to_excel(path, index=False)
    with pytest.raises(ValueError, match="only 0 .* and 1"):
        load_dataset(path)
