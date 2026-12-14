"""Batch / single-record inference with the saved pipeline.

Usage (from repo root):
    python -m src.predict                                   # score a built-in sample applicant
    python -m src.predict --input new_applicants.csv --output reports/predictions.csv
    python -m src.predict --input new.csv --threshold 0.3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing import MODEL_PATH, RAW_FEATURES

RISK_BANDS = {"bins": [-0.001, 0.10, 0.30, 1.0], "labels": ["LOW", "MEDIUM", "HIGH"]}

SAMPLE_APPLICANT = {
    "age": 34, "annual_income": 48_000, "employment_years": 6.5, "credit_history_years": 9.0,
    "loan_amount": 22_000, "monthly_debt_payments": 1_450, "credit_limit": 15_000,
    "current_balance": 11_800, "prev_month_balance": 8_900, "num_credit_lines": 4,
    "num_late_payments_12m": 2, "num_inquiries_6m": 3,
    "region": "south", "employment_type": "contract", "home_ownership": "rent",
    "loan_purpose": "debt_consolidation",
}


def load_model(path: Path = MODEL_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python -m src.train` first.")
    return joblib.load(path)


def predict_risk(df: pd.DataFrame, model=None, threshold: float = 0.5) -> pd.DataFrame:
    """Return default probability, risk band and binary decision for each row.

    Missing columns / values are tolerated - the pipeline imputes them.
    """
    model = model or load_model()
    X = df.reindex(columns=RAW_FEATURES)  # extra columns (id, target) ignored; absent ones -> NaN
    proba = model.predict_proba(X)[:, 1]

    out = pd.DataFrame(index=df.index)
    if "customer_id" in df:
        out["customer_id"] = df["customer_id"]
    out["default_probability"] = proba.round(4)
    out["risk_band"] = pd.cut(proba, bins=RISK_BANDS["bins"], labels=RISK_BANDS["labels"]).astype(str)
    out["predicted_default"] = (proba >= threshold).astype(int)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score applicants with the trained risk model.")
    parser.add_argument("--input", type=Path, help="CSV with applicant records (default: built-in sample).")
    parser.add_argument("--output", type=Path, help="Optional path to save predictions as CSV.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for predicted_default.")
    args = parser.parse_args()

    df = pd.read_csv(args.input) if args.input else pd.DataFrame([SAMPLE_APPLICANT])
    preds = predict_risk(df, threshold=args.threshold)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        preds.to_csv(args.output, index=False)
        print(f"Saved {len(preds)} predictions -> {args.output}")
    else:
        print(preds.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
