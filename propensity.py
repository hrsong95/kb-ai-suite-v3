"""Time-deposit subscription propensity models (Phase 3 structure).

Intended first dataset: UCI Bank Marketing (Portuguese bank phone campaigns, target `y`).
It can train a subscription-propensity model, but it cannot measure the causal effect of a KB
nudge. Uplift needs separate data with a proper control group (see analytics/uplift.py).

Data-leakage guard: variables known only after the marketing contact must be excluded.
In UCI Bank Marketing, `duration` (call length) is known only after the call ends -> excluded.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from analytics.metrics import classification_metrics

# Columns that leak post-contact information (extend after reviewing each dataset's codebook)
LEAKAGE_COLUMNS = {"duration"}
TARGET_COLUMN = "y"
MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost"]


def drop_leakage(df: pd.DataFrame, extra: set[str] | None = None) -> pd.DataFrame:
    cols = (LEAKAGE_COLUMNS | (extra or set())) & set(df.columns)
    return df.drop(columns=list(cols))


def _preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])


def build_model(name: str, X: pd.DataFrame, pos_weight: float = 1.0) -> Pipeline:
    if name == "Logistic Regression":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    elif name == "XGBoost":
        from xgboost import XGBClassifier

        clf = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                            scale_pos_weight=pos_weight, eval_metric="logloss", random_state=42)
    else:
        raise ValueError(name)
    return Pipeline([("prep", _preprocessor(X)), ("clf", clf)])


def train_and_compare(df: pd.DataFrame, target: str = TARGET_COLUMN, test_size: float = 0.25, seed: int = 42,
                      extra_leakage: set[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Train the three models on a stratified split and return (metrics table, fitted models)."""
    data = drop_leakage(df, extra_leakage)
    y = data[target]
    if y.dtype == object:
        y = y.str.lower().map({"yes": 1, "no": 0})
    X = data.drop(columns=[target])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    rows, models = [], {}
    for name in MODEL_NAMES:
        model = build_model(name, X_tr, pos_weight).fit(X_tr, y_tr)
        prob = model.predict_proba(X_te)[:, 1]
        rows.append({"model": name, **classification_metrics(y_te, prob)})
        models[name] = model
    return pd.DataFrame(rows), models
