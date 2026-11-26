# FraudGuard AI

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-8B5CF6)

**FraudGuard AI** is a research-oriented transaction monitoring dashboard that analyzes a synthetic demo workbook and can train and compare fraud classifiers on it. It includes a dark fintech analytics UI, leakage-aware training, single and batch scoring, and held-out evaluation reports.

> The included `creditcard_demo.xlsx` is **synthetic demo data**, not the original Kaggle dataset. Dashboard statistics describe only that workbook. Any model metrics trained on it do **not** represent real-world fraud detection performance. This is not a payment processor or production fraud decision system; do not use its outputs to authorize, decline, or block transactions.

## Project overview

Card fraud detection is an imbalanced classification problem: fraud examples are exceptionally rare, so accuracy can look excellent while fraud is missed. FraudGuard reports precision, recall, F1, ROC-AUC, average precision (PR-AUC), and confusion matrices. It selects a model by held-out PR-AUC, then recall, then F1 rather than accuracy alone.

### Features

- Seven Streamlit views: Overview, Fraud Detection, Transaction Explorer, Analytics & Insights, Model Performance, Batch Prediction, and About.
- Dataset-derived class counts, amount/time analyses, correlations, recent rows, and sample predictions.
- Single-transaction scoring and validated CSV batch scoring with downloadable results.
- Four tuned classifiers, stratified cross-validation, SMOTE applied only within training folds, and an untouched stratified test split.
- Persisted model pipelines and evaluation metadata; the app displays a setup message if model files are missing.
- Tests covering feature validation, preprocessing, artifact loading, single/batch predictions, and invalid input.

## Dataset

The application reads `data/creditcard_demo.xlsx` with Pandas `read_excel()` and the `openpyxl` engine. The workbook must contain the columns `Time`, `V1`–`V28`, `Amount`, and `Class` (`0` legitimate, `1` fraud). Missing workbooks, invalid Excel files, or missing columns are reported clearly. The current workbook is synthetic demo data.

`V1`–`V28` are anonymous numeric feature fields, not interpretable cardholder or merchant attributes; their synthetic generation details are not provided here. `Time` is elapsed seconds and `Amount` is the transaction amount. Although the schema resembles a common fraud dataset, the demo records are synthetic; statistics, correlations, predictions, and any trained evaluation metrics are for demonstration only and must not be presented as real-world results.

## Machine-learning workflow

1. Validate the source schema, drop incomplete rows and exact duplicate rows, and verify binary labels.
2. Make a reproducible 80/20 stratified train/test split before fitting any transformations.
3. Use a scikit-learn `ColumnTransformer` to scale `Time` and `Amount`; anonymous feature columns remain as provided.
4. Put preprocessing, SMOTE, and the estimator in an imbalanced-learn pipeline. During cross-validation every transformation and synthetic minority example is learned from that fold's training partition only. The test set is never resampled.
5. Tune Logistic Regression, Decision Tree, Random Forest, and XGBoost using stratified CV and average precision.
6. Evaluate best estimators on the held-out test split and persist all model pipelines plus curves/metrics in `models/registry.json`.

SMOTE balances the training partition by creating synthetic minority examples; it does not add real fraud observations. It may affect precision and should be assessed against operational review capacity. Threshold selection is an additional decision: more recall often means more false-positive alerts. Current prediction labels use each estimator's default 0.5 decision threshold; risk bands are visual aids, not calibrated policy thresholds.

## Architecture

```text
app/
  main.py                 Streamlit shell and sidebar
  components/ui.py        Shared styling, status, and cached resource access
  pages/                  Seven dashboard views
  styles/styles.css       Premium dark theme
src/
  data_loader.py          Excel demo data loading and schema validation
  preprocessing.py        Input validation and feature transformer
  eda.py                  Dataset summary utilities
  train.py                CV, tuning, evaluation, and model artifact creation
  evaluate.py             Held-out metrics and model-selection policy
  predict.py              Single/batch inference and risk bands
  model_utils.py           Registry and artifact loading
tests/                    Pytest coverage
data/                     creditcard_demo.xlsx synthetic demo workbook
models/                   Generated model files (not committed by default)
reports/                  Generated comparison summary
```

## Local installation and run

Requires Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The repository expects `data/creditcard_demo.xlsx`. To start the dashboard:

```bash
python run.py
# Or: streamlit run app/main.py
```

The application can start without the dataset or trained models; data-dependent pages explain what setup is missing instead of showing fabricated analytics.

## Train models

```bash
python -m src.train
```

Optional workbook path and CV split count:

```bash
python -m src.train --data data/creditcard_demo.xlsx --model-dir models --report-dir reports --cv-splits 3
```

Training runs grid search for all four estimators and can take several minutes or longer depending on CPU and available memory. It writes one compressed joblib pipeline per model, `models/registry.json`, and `reports/model_comparison.csv`. Metrics generated from the synthetic workbook only describe that demo data and do not estimate real-world performance. Pickle/joblib files can execute code when loaded: only load artifacts that you created or trust.

## Tests

```bash
python -m pytest -q
```

The tests use small in-memory fixtures for mechanics only; those fixture predictions are not project evaluation results. Training metrics are calculated from the provided synthetic demo workbook and must not be presented as real-world fraud detection results.

## Evaluation metrics

The Model Performance page shows results from the held-out test split only. When trained on the included synthetic demo workbook, these are demo-only metrics—not evidence of real-world fraud detection:

- **Precision:** share of model-flagged transactions that are labeled fraud.
- **Recall:** share of labeled fraud transactions found by the model.
- **F1:** harmonic mean of precision and recall.
- **PR-AUC / average precision:** precision-recall ranking quality; particularly informative under severe class imbalance.
- **ROC-AUC:** ranking quality across false-positive rates.
- **Confusion matrix:** true/false positives and negatives at the estimator's default threshold.

No scores are published in this README because training has not been run against the dataset in this workspace.

## Screenshots

Screenshots can be added here after running the application with the dataset and trained model artifacts available.

## Streamlit Community Cloud

1. Push this repository to GitHub.
2. Ensure `data/creditcard_demo.xlsx` is available to the deployment. It is synthetic demo data; do not imply metrics trained on it represent real-world detection quality.
3. Train the models in a trusted environment. The `models/` artifacts are excluded by default; if deploying pre-trained models, explicitly add the generated trusted model files and `registry.json` to your deployment repository, or adapt artifact loading to an approved model store.
4. In Streamlit Community Cloud, select the repository, branch, and `app/main.py` as the entry point. The root `requirements.txt` is used for dependencies.
5. Confirm the deployment has access to both the expected data and a compatible trained model. Without them the app will show setup guidance; successful deployment is not implied by this repository.

## Future improvements

- Calibrate probabilities and choose operating thresholds on a validation split using an explicit review-cost objective.
- Add temporal and external validation, drift monitoring, and model version lineage.
- Add explainability methods such as SHAP with careful interpretation of anonymous features.
- Add secure storage, authentication, audit trails, and privacy/compliance controls before any production adaptation.

## License

The application source is intended as an educational showcase. The synthetic demo workbook is not the Kaggle dataset; do not use project outputs as real-world detection evidence.
