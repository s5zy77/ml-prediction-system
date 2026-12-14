"""Evaluation utilities (hold-out metrics, confusion matrix) and a CLI."""
from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)

from src.preprocessing import MODEL_PATH, REPORTS_DIR, load_data, split_data


def evaluate_pipeline(pipeline, X, y, threshold: float = 0.5) -> dict:
    """Compute classification metrics at a given probability threshold."""
    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n_samples": int(len(y)),
        "positive_rate": float(np.mean(y)),
    }


def save_holdout_report(pipeline, X, y, threshold: float = 0.5) -> dict:
    """Write reports/holdout_metrics.json and reports/classification_report.txt."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = evaluate_pipeline(pipeline, X, y, threshold)
    (REPORTS_DIR / "holdout_metrics.json").write_text(json.dumps(metrics, indent=2))

    pred = (pipeline.predict_proba(X)[:, 1] >= threshold).astype(int)
    report = classification_report(y, pred, target_names=["non-default", "default"], zero_division=0)
    (REPORTS_DIR / "classification_report.txt").write_text(report)
    return metrics


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit(f"No model found at {MODEL_PATH}. Run `python -m src.train` first.")
    pipeline = joblib.load(MODEL_PATH)
    _, X_test, _, y_test = split_data(load_data())
    metrics = save_holdout_report(pipeline, X_test, y_test)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
