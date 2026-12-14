"""Data loading, feature engineering and the reproducible preprocessing pipeline."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "risk_dataset.csv"
MODEL_PATH = ROOT_DIR / "models" / "best_risk_model.joblib"
MODEL_META_PATH = ROOT_DIR / "models" / "model_metadata.json"
REPORTS_DIR = ROOT_DIR / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "default"

RAW_NUMERIC = [
    "age", "annual_income", "employment_years", "credit_history_years",
    "loan_amount", "monthly_debt_payments", "credit_limit", "current_balance",
    "prev_month_balance", "num_credit_lines", "num_late_payments_12m", "num_inquiries_6m",
]
CATEGORICAL = ["region", "employment_type", "home_ownership", "loan_purpose"]
ENGINEERED = [
    "debt_to_income", "loan_to_income", "credit_utilization", "utilization_velocity",
    "dti_x_utilization", "late_payments_x_utilization", "inquiry_intensity",
]
NUMERIC_FEATURES = RAW_NUMERIC + ENGINEERED
RAW_FEATURES = RAW_NUMERIC + CATEGORICAL


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the dataset; generate it on the fly if it does not exist yet."""
    path = Path(path)
    if not path.exists():
        from data.generate_data import generate_dataset  # local import (run from repo root)

        path.parent.mkdir(parents=True, exist_ok=True)
        generate_dataset().to_csv(path, index=False)
        print(f"[data] {path.name} not found - generated synthetic dataset at {path}")
    return pd.read_csv(path)


def split_data(df: pd.DataFrame):
    """Deterministic, stratified train / hold-out split."""
    X, y = df[RAW_FEATURES], df[TARGET].astype(int)
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


# ---------------------------------------------------------------------------
# Domain-driven feature engineering
# ---------------------------------------------------------------------------
class RiskFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds credit-risk features. Stateless, NaN-safe (divide-by-zero -> NaN).

    Engineered features:
      debt_to_income              annualised debt payments / annual income
      loan_to_income              requested loan / annual income
      credit_utilization          balance / credit limit
      utilization_velocity        month-over-month balance change / credit limit
      dti_x_utilization           interaction of debt burden and utilization
      late_payments_x_utilization interaction of delinquency history and utilization
      inquiry_intensity           recent inquiries per year of credit history
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()

        for col in RAW_NUMERIC:  # robust to missing columns / None / strings
            df[col] = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
        for col in CATEGORICAL:  # normalise None/pd.NA -> np.nan for the imputer
            if col not in df:
                df[col] = np.nan
            df[col] = df[col].astype("object").where(df[col].notna(), np.nan)

        income = df["annual_income"].where(df["annual_income"] > 0)
        limit = df["credit_limit"].where(df["credit_limit"] > 0)

        df["debt_to_income"] = df["monthly_debt_payments"] * 12 / income
        df["loan_to_income"] = df["loan_amount"] / income
        df["credit_utilization"] = df["current_balance"] / limit
        df["utilization_velocity"] = (df["current_balance"] - df["prev_month_balance"]) / limit
        df["dti_x_utilization"] = df["debt_to_income"] * df["credit_utilization"]
        df["late_payments_x_utilization"] = df["num_late_payments_12m"] * df["credit_utilization"]
        df["inquiry_intensity"] = df["num_inquiries_6m"] / (df["credit_history_years"] + 1.0)

        return df.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# Pipeline builders
# ---------------------------------------------------------------------------
def build_column_transformer() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL),
        ],
        remainder="drop",  # drops customer_id and any other non-listed columns
    )


def build_pipeline(estimator) -> Pipeline:
    """Full pipeline: feature engineering -> preprocessing -> classifier."""
    return Pipeline([
        ("features", RiskFeatureEngineer()),
        ("preprocess", build_column_transformer()),
        ("clf", estimator),
    ])
