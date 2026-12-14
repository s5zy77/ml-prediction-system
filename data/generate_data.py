"""Synthetic credit / enterprise risk dataset generator.

Produces a realistic tabular dataset with:
  * numerical + categorical features
  * correlated risk drivers (debt burden, utilization, delinquencies, ...)
  * missing values (MCAR and MNAR patterns)
  * class imbalance (~8% default rate by default)

Usage:
    python data/generate_data.py
    python data/generate_data.py --rows 50000 --seed 7 --default-rate 0.06
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "risk_dataset.csv"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_intercept(z: np.ndarray, target_rate: float) -> float:
    """Bisection search for an intercept so mean(sigmoid(z + b)) == target_rate."""
    lo, hi = -25.0, 25.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _sigmoid(z + mid).mean() > target_rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


def generate_dataset(n_rows: int = 20_000, seed: int = 42, default_rate: float = 0.08) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ---- Categorical attributes ------------------------------------------------
    region = rng.choice(["north", "south", "east", "west", "central"], size=n_rows,
                        p=[0.22, 0.20, 0.23, 0.20, 0.15])
    employment_type = rng.choice(["salaried", "self_employed", "contract", "retired"], size=n_rows,
                                 p=[0.60, 0.17, 0.15, 0.08])
    home_ownership = rng.choice(["rent", "mortgage", "own"], size=n_rows, p=[0.40, 0.40, 0.20])
    loan_purpose = rng.choice(
        ["debt_consolidation", "home_improvement", "business", "education", "medical", "other"],
        size=n_rows, p=[0.32, 0.18, 0.14, 0.12, 0.10, 0.14],
    )

    # ---- Demographics & income -------------------------------------------------
    age = np.clip(rng.normal(42, 12, n_rows), 21, 75).round()
    income_mult = pd.Series(employment_type).map(
        {"salaried": 1.0, "self_employed": 1.15, "contract": 0.9, "retired": 0.7}
    ).to_numpy()
    annual_income = np.clip(rng.lognormal(np.log(55_000), 0.5, n_rows) * income_mult, 12_000, 400_000).round()

    employment_years = np.minimum(age - 21, rng.gamma(2.0, 4.0, n_rows)).clip(0).round(1)
    credit_history_years = np.minimum(age - 18, rng.gamma(3.0, 4.0, n_rows)).clip(0.5).round(1)

    # ---- Credit exposure -------------------------------------------------------
    loan_amount = (annual_income * rng.uniform(0.05, 0.60, n_rows)).round()
    monthly_debt_payments = (annual_income / 12 * np.clip(rng.beta(2, 5, n_rows), 0, 0.85)).round(2)
    credit_limit = np.clip(annual_income * rng.uniform(0.10, 0.80, n_rows), 1_000, None).round()

    base_util = rng.beta(2, 4, n_rows)
    current_balance = (credit_limit * base_util).round(2)
    prev_util = np.clip(base_util + rng.normal(0, 0.10, n_rows), 0, 1.2)
    prev_month_balance = (credit_limit * prev_util).round(2)

    num_credit_lines = np.clip(rng.poisson(5, n_rows) + 1, 1, 20)
    num_late_payments_12m = rng.poisson(0.25 + 1.6 * base_util)
    num_inquiries_6m = rng.poisson(1.2, n_rows)

    # ---- Latent risk score -> default label -----------------------------------
    dti = monthly_debt_payments * 12 / annual_income
    lti = loan_amount / annual_income
    util = current_balance / credit_limit
    velocity = (current_balance - prev_month_balance) / credit_limit

    emp_eff = pd.Series(employment_type).map(
        {"salaried": -0.20, "self_employed": 0.25, "contract": 0.30, "retired": 0.0}).to_numpy()
    home_eff = pd.Series(home_ownership).map({"rent": 0.25, "mortgage": 0.0, "own": -0.30}).to_numpy()
    purpose_eff = pd.Series(loan_purpose).map(
        {"debt_consolidation": 0.15, "home_improvement": -0.15, "business": 0.40,
         "education": 0.0, "medical": 0.30, "other": 0.10}).to_numpy()

    z = (
        2.5 * dti + 1.8 * lti + 2.0 * util + 3.0 * velocity
        + 0.45 * num_late_payments_12m + 0.15 * num_inquiries_6m
        - 0.04 * credit_history_years - 0.03 * employment_years
        - 0.60 * np.log(annual_income / 55_000)
        + 0.8 * dti * util  # non-linear interaction
        + emp_eff + home_eff + purpose_eff
        + rng.normal(0, 0.5, n_rows)
    )
    z = z + _calibrate_intercept(z, default_rate)
    default = (rng.random(n_rows) < _sigmoid(z)).astype(int)

    df = pd.DataFrame({
        "customer_id": np.arange(100_000, 100_000 + n_rows),
        "age": age,
        "annual_income": annual_income,
        "employment_years": employment_years,
        "credit_history_years": credit_history_years,
        "loan_amount": loan_amount,
        "monthly_debt_payments": monthly_debt_payments,
        "credit_limit": credit_limit,
        "current_balance": current_balance,
        "prev_month_balance": prev_month_balance,
        "num_credit_lines": num_credit_lines,
        "num_late_payments_12m": num_late_payments_12m,
        "num_inquiries_6m": num_inquiries_6m,
        "region": region,
        "employment_type": employment_type,
        "home_ownership": home_ownership,
        "loan_purpose": loan_purpose,
        "default": default,
    })

    # ---- Inject missing values -------------------------------------------------
    # MCAR (missing completely at random)
    mcar_rates = {
        "employment_years": 0.05, "credit_history_years": 0.04, "monthly_debt_payments": 0.03,
        "prev_month_balance": 0.06, "num_inquiries_6m": 0.03, "region": 0.02,
        "home_ownership": 0.04, "loan_purpose": 0.01,
    }
    for col, rate in mcar_rates.items():
        df.loc[rng.random(n_rows) < rate, col] = np.nan

    # MNAR-style: self-employed / contract applicants more often omit income
    income_missing_p = np.where(np.isin(employment_type, ["self_employed", "contract"]), 0.12, 0.03)
    df.loc[rng.random(n_rows) < income_missing_p, "annual_income"] = np.nan

    # Higher-utilization customers sometimes lack a reported credit limit
    limit_missing_p = np.where(util > 0.6, 0.08, 0.02)
    df.loc[rng.random(n_rows) < limit_missing_p, "credit_limit"] = np.nan

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic risk dataset.")
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--default-rate", type=float, default=0.08)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    df = generate_dataset(args.rows, args.seed, args.default_rate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print(f"Saved {len(df):,} rows x {df.shape[1]} cols -> {args.output}")
    print(f"Default rate: {df['default'].mean():.2%}")
    print("Missing values per column:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string())


if __name__ == "__main__":
    main()
