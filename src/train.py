import argparse
import json
import logging
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import FEATURES, TARGET, load_dataset
from src.eda import dataset_summary
from src.evaluate import evaluate_predictions, select_best_model
from src.model_utils import MODEL_DIR, ROOT
from src.preprocessing import build_feature_transformer

LOG = logging.getLogger("fraudguard.train")
SEED = 42
TEST_SIZE = 0.2


def build_searches(cv_splits: int = 3) -> dict[str, GridSearchCV]:
    """Create leakage-safe searches: scaling and SMOTE are refit within each CV fold."""
    from sklearn.ensemble import RandomForestClassifier

    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError("XGBoost is required. Install project dependencies first.") from exc

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=SEED)
    common = [
        ("preprocess", build_feature_transformer()),
        ("smote", SMOTE(random_state=SEED, k_neighbors=3)),
    ]
    definitions = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1500, class_weight=None, random_state=SEED),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
            {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 5]},
        ),
        "Random Forest": (
            RandomForestClassifier(
                random_state=SEED,
                n_jobs=1,
                class_weight="balanced_subsample",
            ),
            {
                "model__n_estimators": [150, 300],
                "model__max_depth": [None, 12],
                "model__min_samples_leaf": [1, 3],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                random_state=SEED,
                eval_metric="logloss",
                n_jobs=1,
                tree_method="hist",
            ),
            {
                "model__n_estimators": [150, 300],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
    }
    return {
        name: GridSearchCV(
            Pipeline([*common, ("model", estimator)]),
            param_grid=parameters,
            scoring="average_precision",
            cv=cv,
            n_jobs=1,
            refit=True,
            verbose=1,
        )
        for name, (estimator, parameters) in definitions.items()
    }


def train_models(
    data_path: str | Path | None = None,
    model_dir: str | Path = MODEL_DIR,
    report_dir: str | Path | None = None,
    *,
    cv_splits: int = 3,
) -> dict[str, object]:
    frame = load_dataset(data_path)
    frame[FEATURES] = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    frame[FEATURES] = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    profile = dataset_summary(frame)
    rows_with_missing = int(frame[[*FEATURES, TARGET]].isna().any(axis=1).sum())
    frame = frame.dropna(subset=[*FEATURES, TARGET])
    rows_after_missing = len(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)
    if not frame[TARGET].isin([0, 1]).all():
        raise ValueError("Class column must contain only 0 (legitimate) and 1 (fraud).")
    if cv_splits < 2:
        raise ValueError("Cross-validation requires at least 2 folds.")
    class_counts = frame[TARGET].value_counts()
    minimum_train_minority = (
        int(class_counts.min()) - math.ceil(int(class_counts.min()) / cv_splits)
        if len(class_counts) == 2
        else 0
    )
    if len(class_counts) != 2 or minimum_train_minority < 4:
        raise ValueError(
            "Each class needs enough examples for stratified CV and the SMOTE "
            "training folds (at least 4 minority examples per CV training fold)."
        )
    x_train, x_test, y_train, y_test = train_test_split(
        frame[FEATURES],
        frame[TARGET].astype(int),
        test_size=TEST_SIZE,
        stratify=frame[TARGET],
        random_state=SEED,
    )
    destination = Path(report_dir) if report_dir else ROOT / "reports"
    destination.mkdir(parents=True, exist_ok=True)
    profile["rows_after_cleaning"] = int(len(frame))
    profile["rows_dropped_for_missing_values"] = rows_with_missing
    profile["rows_dropped_as_duplicates"] = int(rows_after_missing - len(frame))
    profile["fraud_to_legitimate_ratio"] = float(
        class_counts.loc[1] / class_counts.loc[0]
    )
    (destination / "dataset_profile.json").write_text(
        json.dumps(profile, indent=2), encoding="utf-8"
    )
    searches = build_searches(cv_splits=cv_splits)
    output_dir = Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {}
    for name, search in searches.items():
        LOG.info("Tuning %s using stratified cross-validation.", name)
        search.fit(x_train, y_train)
        model = search.best_estimator_
        probability = model.predict_proba(x_test)[:, 1]
        prediction = model.predict(x_test)
        results[name] = {
            "metrics": evaluate_predictions(y_test, prediction, probability),
            "best_params": search.best_params_,
            "cv_pr_auc": float(search.best_score_),
            "artifact": f"{_slug(name)}.joblib",
        }
        joblib.dump(model, output_dir / results[name]["artifact"], compress=3)
        LOG.info(
            "%s: PR-AUC %.4f, recall %.4f, precision %.4f",
            name,
            results[name]["metrics"]["pr_auc"],
            results[name]["metrics"]["recall"],
            results[name]["metrics"]["precision"],
        )

    best_model = select_best_model(results)
    registry = {
        "best_model": best_model,
        "selection_policy": "PR-AUC, then fraud recall, then F1 on held-out stratified test data",
        "dataset": str(Path(data_path).resolve()) if data_path else "data/creditcard_demo.xlsx",
        "dataset_rows_after_cleaning": int(len(frame)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "class_distribution": {
            "legitimate": int((frame[TARGET] == 0).sum()),
            "fraud": int((frame[TARGET] == 1).sum()),
        },
        "seed": SEED,
        "test_size": TEST_SIZE,
        "models": results,
    }
    registry_path = output_dir / "registry.json"
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    summary = pd.DataFrame(
        [
            {"model": name, **details["metrics"], "cv_pr_auc": details["cv_pr_auc"]}
            for name, details in results.items()
        ]
    )
    summary.to_csv(destination / "model_comparison.csv", index=False)
    LOG.info("Best model: %s. Registry saved at %s", best_model, registry_path)
    return registry


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FraudGuard AI models.")
    parser.add_argument("--data", type=Path, help="Path to the synthetic demo Excel workbook")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--cv-splits", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train_models(args.data, args.model_dir, args.report_dir, cv_splits=args.cv_splits)


if __name__ == "__main__":
    main()
