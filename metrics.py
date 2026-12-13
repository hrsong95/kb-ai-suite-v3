"""Classification metrics for the propensity models (Phase 3).

These functions only compute metrics from real predictions; nothing is pre-filled.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC": average_precision_score(y_true, y_prob),
    }


def lift_by_decile(y_true, y_prob, n_bins: int = 10):
    """Response rate by score decile (for comparing targeting strategies)."""
    import pandas as pd

    df = pd.DataFrame({"y": np.asarray(y_true).astype(int), "p": np.asarray(y_prob, dtype=float)})
    df["decile"] = pd.qcut(df["p"].rank(method="first", ascending=False), n_bins, labels=range(1, n_bins + 1))
    out = df.groupby("decile", observed=True).agg(n=("y", "size"), responders=("y", "sum"), response_rate=("y", "mean")).reset_index()
    base = df["y"].mean()
    out["lift"] = out["response_rate"] / base if base > 0 else np.nan
    return out
