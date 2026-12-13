"""A/B test and uplift analysis (Phase 3 structure).

Requires data with a randomised treatment indicator and an outcome, e.g. a randomised marketing
experiment or the campaign_assignments table once real responses exist. No results are simulated.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def ab_test_summary(df: pd.DataFrame, group_col: str = "group_label", outcome_col: str = "converted",
                    treatment: str = "treatment", control: str = "control") -> dict:
    """Response rates, absolute uplift, two-proportion z-test and 95% CI."""
    t = df[df[group_col] == treatment][outcome_col].astype(int)
    c = df[df[group_col] == control][outcome_col].astype(int)
    n1, n0 = len(t), len(c)
    if n1 == 0 or n0 == 0:
        raise ValueError("처리군과 통제군 데이터가 모두 필요합니다.")
    p1, p0 = t.mean(), c.mean()
    pooled = (t.sum() + c.sum()) / (n1 + n0)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0)) or float("nan")
    z = (p1 - p0) / se_pooled if se_pooled else float("nan")
    p_value = math.erfc(abs(z) / math.sqrt(2)) if not math.isnan(z) else float("nan")
    se = math.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    return {"n_treatment": n1, "n_control": n0, "rate_treatment": p1, "rate_control": p0, "uplift": p1 - p0,
            "ci95_low": p1 - p0 - 1.96 * se, "ci95_high": p1 - p0 + 1.96 * se, "z": z, "p_value": p_value}


def required_sample_size(p_control: float, min_uplift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Per-group sample size for a two-proportion test (normal approximation)."""
    from statistics import NormalDist

    z_a = NormalDist().inv_cdf(1 - alpha / 2)
    z_b = NormalDist().inv_cdf(power)
    p1 = p_control + min_uplift
    pbar = (p_control + p1) / 2
    num = (z_a * math.sqrt(2 * pbar * (1 - pbar)) + z_b * math.sqrt(p_control * (1 - p_control) + p1 * (1 - p1))) ** 2
    return int(math.ceil(num / (min_uplift ** 2)))


def t_learner_uplift(df: pd.DataFrame, features: list[str], treatment_col: str, outcome_col: str, model_factory=None) -> np.ndarray:
    """Two-model (T-learner) uplift: P(y|x, treated) - P(y|x, control)."""
    from sklearn.ensemble import GradientBoostingClassifier

    make = model_factory or (lambda: GradientBoostingClassifier(random_state=42))
    t = df[df[treatment_col] == 1]
    c = df[df[treatment_col] == 0]
    m1 = make().fit(t[features], t[outcome_col])
    m0 = make().fit(c[features], c[outcome_col])
    return m1.predict_proba(df[features])[:, 1] - m0.predict_proba(df[features])[:, 1]


def uplift_by_decile(uplift_scores, treatment, outcome, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"u": uplift_scores, "t": np.asarray(treatment).astype(int), "y": np.asarray(outcome).astype(int)})
    df["decile"] = pd.qcut(df["u"].rank(method="first", ascending=False), n_bins, labels=range(1, n_bins + 1))
    g = df.groupby(["decile", "t"], observed=True)["y"].mean().unstack()
    g.columns = ["rate_control", "rate_treatment"]
    g["observed_uplift"] = g["rate_treatment"] - g["rate_control"]
    return g.reset_index()
