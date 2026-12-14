"""Benchmark candidate models with StratifiedKFold CV, pick the best, persist it.

Usage (from repo root):
    python -m src.train
    python -m src.train --folds 5 --select-by f1
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.evaluate import save_holdout_report
from src.preprocessing import (
    MODEL_META_PATH, MODEL_PATH, RANDOM_STATE, REPORTS_DIR,
    build_pipeline, load_data, split_data,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("train")

SCORING = {
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def get_models(seed: int = RANDOM_STATE) -> dict:
    return {
        "logistic_regression": LogisticRegression(
            C=0.5, max_iter=2000, class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=seed),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=seed),
    }


def benchmark(X, y, n_folds: int = 5, seed: int = RANDOM_STATE):
    """Cross-validate every model; return (summary_df, per_fold_df)."""
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    summary_rows, fold_rows = [], []

    for name, estimator in get_models(seed).items():
        log.info("Benchmarking %s (%d-fold stratified CV)...", name, n_folds)
        t0 = time.time()
        res = cross_validate(
            build_pipeline(estimator), X, y, cv=cv, scoring=SCORING,
            return_train_score=True, n_jobs=1,
        )
        elapsed = time.time() - t0

        for i in range(n_folds):
            fold_rows.append({
                "model": name, "fold": i + 1,
                "precision": res["test_precision"][i],
                "recall": res["test_recall"][i],
                "f1": res["test_f1"][i],
                "train_f1": res["train_f1"][i],
            })
            log.info("  fold %d | P=%.3f  R=%.3f  F1=%.3f  (train F1=%.3f)", i + 1,
                     res["test_precision"][i], res["test_recall"][i],
                     res["test_f1"][i], res["train_f1"][i])

        row = {"model": name}
        for m in ["precision", "recall", "f1", "roc_auc", "pr_auc"]:
            row[f"{m}_mean"] = res[f"test_{m}"].mean()
            row[f"{m}_std"] = res[f"test_{m}"].std()
        row["train_f1_mean"] = res["train_f1"].mean()
        row["f1_overfit_gap"] = row["train_f1_mean"] - row["f1_mean"]  # large gap => overfitting
        row["cv_time_sec"] = elapsed
        summary_rows.append(row)

        log.info("  => F1 %.3f ± %.3f | overfit gap %.3f", row["f1_mean"], row["f1_std"], row["f1_overfit_gap"])

    return pd.DataFrame(summary_rows), pd.DataFrame(fold_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark risk models.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--select-by", default="f1", choices=["f1", "precision", "recall", "roc_auc", "pr_auc"],
                        help="CV metric (mean) used to select the best model.")
    args = parser.parse_args()

    df = load_data()
    log.info("Loaded %d rows | default rate %.2f%%", len(df), 100 * df["default"].mean())
    X_train, X_test, y_train, y_test = split_data(df)
    log.info("Train: %d rows | Hold-out: %d rows", len(X_train), len(X_test))

    summary, folds = benchmark(X_train, y_train, args.folds)

    sort_col = f"{args.select_by}_mean"
    summary = summary.sort_values(sort_col, ascending=False).reset_index(drop=True)
    best_name = summary.loc[0, "model"]
    summary["selected"] = summary["model"] == best_name

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(REPORTS_DIR / "benchmark_results.csv", index=False)
    folds.round(4).to_csv(REPORTS_DIR / "cv_fold_scores.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\n=== Benchmark results (mean over folds, train split only) ===")
        print(summary.round(3).to_string(index=False))

    # Refit best pipeline on the full training split, then score the untouched hold-out set.
    log.info("Best model by %s: %s - refitting on full training split", sort_col, best_name)
    best_pipeline = build_pipeline(get_models()[best_name]).fit(X_train, y_train)

    holdout = save_holdout_report(best_pipeline, X_test, y_test)
    log.info("Hold-out | P=%.3f R=%.3f F1=%.3f ROC-AUC=%.3f PR-AUC=%.3f",
             holdout["precision"], holdout["recall"], holdout["f1"], holdout["roc_auc"], holdout["pr_auc"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    MODEL_META_PATH.write_text(json.dumps({
        "model": best_name,
        "selected_by": sort_col,
        "cv_folds": args.folds,
        "random_state": RANDOM_STATE,
        "cv_scores": summary.loc[0].drop(["model", "selected"]).astype(float).round(4).to_dict(),
        "holdout_metrics": holdout,
    }, indent=2))

    log.info("Saved model   -> %s", MODEL_PATH)
    log.info("Saved reports -> %s", REPORTS_DIR)


if __name__ == "__main__":
    main()
