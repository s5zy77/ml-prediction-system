# ml-prediction-system

End-to-end **tabular classification & risk prediction** system built with
Python, Scikit-learn, Pandas and NumPy. It ships with a synthetic credit-risk
dataset generator, so it runs out of the box with **no external downloads**.

## Features

- **Synthetic dataset** (`data/generate_data.py`): 20k applicants, numerical + categorical
  columns, MCAR/MNAR missing values, and ~8% positive (default) class imbalance.
- **Reproducible pipeline**: custom feature engineering -> `ColumnTransformer`
  (`SimpleImputer` + `StandardScaler` for numerics, `SimpleImputer` + `OneHotEncoder`
  for categoricals) -> classifier, all in one `sklearn.Pipeline` (no train/serve skew).
- **Domain features**: debt-to-income, loan-to-income, credit utilization,
  utilization velocity, and interaction terms (DTI x utilization, late payments x utilization,
  inquiry intensity).
- **Benchmarking**: Logistic Regression vs Random Forest vs Gradient Boosting using
  `StratifiedKFold` CV, logging per-fold Precision / Recall / F1 plus a train-vs-CV
  F1 **overfit gap**.
- **Leakage-safe evaluation**: model selection uses only the training split; a stratified
  20% hold-out set is scored once, for the winner.
- **Artifacts**: best pipeline -> `models/best_risk_model.joblib`,
  summary -> `reports/benchmark_results.csv`.

## Setup

```bash
cd ml-prediction-system
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run all commands from the repository root.

```bash
# 1) (Optional) regenerate the dataset - a copy is already included, and
#    train.py regenerates it automatically if it is missing
python data/generate_data.py

# 2) Benchmark models, select the best, save artifacts (~1-2 min)
python -m src.train

# 3) Re-evaluate the saved model on the hold-out split
python -m src.evaluate

# 4) Score new applicants
python -m src.predict                                    # built-in sample applicant
python -m src.predict --input my_applicants.csv --output reports/predictions.csv
python -m src.predict --input my_applicants.csv --threshold 0.3
```

## Architecture

```
data/generate_data.py --> data/risk_dataset.csv
                                  |
                       src/preprocessing.py
              +-------------------+--------------------+
              | load_data / split_data (stratified)    |
              | RiskFeatureEngineer (stateless)        |
              | ColumnTransformer                      |
              |   num: median impute(+indicators)->scale
              |   cat: constant impute -> one-hot      |
              +-------------------+--------------------+
                                  | Pipeline(features -> preprocess -> clf)
                          src/train.py
        StratifiedKFold CV: LogReg | RandomForest | GradientBoosting
                                  |
 reports/benchmark_results.csv   models/best_risk_model.joblib   reports/holdout_metrics.json
 reports/cv_fold_scores.csv      models/model_metadata.json      reports/classification_report.txt
                                  |
                  src/evaluate.py        src/predict.py
```

| Module | Responsibility |
|---|---|
| `src/preprocessing.py` | Paths/constants, data loading + splitting, feature engineering, pipeline builder |
| `src/train.py` | CV benchmarking, overfit-gap tracking, model selection, persistence |
| `src/evaluate.py` | Hold-out metrics, confusion matrix, classification report |
| `src/predict.py` | Batch/single inference with probability, risk band (LOW/MEDIUM/HIGH) and decision |

## Sample benchmark output

Real output from a run with the default seed (5-fold stratified CV on the 80% training split):

| model | precision | recall | F1 | ROC-AUC | PR-AUC | train F1 | overfit gap | selected |
|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.174 | 0.684 | 0.277 | 0.769 | 0.277 | 0.283 | 0.006 | yes |
| random_forest | 0.391 | 0.112 | 0.174 | 0.750 | 0.243 | 0.979 | 0.805 | |
| gradient_boosting | 0.532 | 0.059 | 0.105 | 0.756 | 0.257 | 0.217 | 0.112 | |

Hold-out (selected model, threshold 0.5): Precision 0.173, Recall 0.702, F1 0.278, ROC-AUC 0.775.

Exact values may vary slightly with library versions and platform.

How to read it:
- **Overfit gap** (train F1 - CV F1): Random Forest memorises the training data (0.98 train F1 vs 0.17 CV).
  Logistic Regression is stable across train and validation.
- Logistic Regression uses `class_weight="balanced"`, which gives high recall at the 0.5 threshold.
  Gradient Boosting is unweighted, so at 0.5 it rarely flags the minority class (high precision, low recall),
  and its F1 is low even though its ROC-AUC is competitive. Threshold tuning (e.g. `--threshold 0.1`)
  would change this ranking.
- Use `--select-by` (`f1`, `precision`, `recall`, `roc_auc`, `pr_auc`) to change the selection
  criterion. In production, tune the decision threshold to your business cost of false
  negatives vs false positives.

## Dataset schema

| Type | Columns |
|---|---|
| Numeric | `age, annual_income, employment_years, credit_history_years, loan_amount, monthly_debt_payments, credit_limit, current_balance, prev_month_balance, num_credit_lines, num_late_payments_12m, num_inquiries_6m` |
| Categorical | `region, employment_type, home_ownership, loan_purpose` |
| Identifier | `customer_id` (ignored by the model) |
| Target | `default` (1 = default, ~8%) |

## Extending

- Add models in `get_models()` in `src/train.py`.
- Add features in `RiskFeatureEngineer.transform` and list them in `ENGINEERED` in `src/preprocessing.py`.
- Swap in real data by replacing `data/risk_dataset.csv` with the same schema.

## License

MIT
