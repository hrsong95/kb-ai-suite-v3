"""Customer behaviour engine: interest scoring for deposit-nudge target selection.

Now: a transparent RULE-BASED interest score (0-100). It is NOT a subscription probability and NOT a
validated model; the weights are research assumptions shown on screen.

Later: a trained propensity model (Logistic Regression / Random Forest / XGBoost) can be plugged in by
saving models/propensity_model.joblib with models/propensity_model.json (metadata with "feature_columns",
"model_name", "trained_on", "applicable_to_platform_features": true). Until then the rule-based scorer is used.

Three different quantities are kept apart on purpose:
  1) interest score (this rule-based score)       — ranks customers, not a probability
  2) subscription probability (trained model)     — P(join | customer), needs labelled data
  3) nudge effect / uplift (causal)               — P(join | nudge) - P(join | no nudge), needs a
                                                     randomised control group (see analytics/uplift.py)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from core import config, database

RULE_WEIGHTS = {
    "idle_funds": 30,        # idle funds scaled to 30M KRW
    "idle_persistence": 10,  # idle funds kept for >= IDLE_PERSIST_MONTHS months
    "maturity": 25,          # deposit maturing within 60 days (or matured, not re-deposited)
    "inflow_surge": 10,      # last-month inflow >= 1.5x prior average
    "deposit_history": 10,   # has held a time deposit before
    "interest_signal": 15,   # rate alert or watchlist registered by the customer
}
RULE_TABLE = [
    ("여유자금 규모", "idle_funds", "여유자금 3,000만 원 이상이면 만점, 비례 배점"),
    ("장기 유휴자금", "idle_persistence", f"여유자금이 {config.IDLE_PERSIST_MONTHS}개월 이상 연속 유지"),
    ("예금 만기 도래", "maturity", "60일 내 만기 또는 만기 후 미재예치 자금 보유"),
    ("목돈 유입", "inflow_surge", "최근 1개월 입금이 직전 평균의 1.5배 이상"),
    ("금융상품 이용 이력", "deposit_history", "정기예금 보유 이력"),
    ("관심·알림 설정", "interest_signal", "고객이 금리 알림 또는 관심상품을 등록"),
]
COMPONENT_LABELS = {"s_idle": "여유자금 규모", "s_persist": "장기 유휴자금", "s_maturity": "예금 만기 도래",
                    "s_surge": "목돈 유입", "s_history": "상품 이용 이력", "s_interest": "관심·알림 설정"}


@dataclass
class ScorerInfo:
    method: str
    label: str
    is_probability: bool
    evidence: str
    note: str


def interest_signal_customers() -> set[str]:
    """Customers who expressed interest themselves (rate alert or watchlist)."""
    rows = database.query_all(
        "SELECT DISTINCT customer_id FROM alert_rules WHERE status IN ('active','triggered') "
        "UNION SELECT DISTINCT customer_id FROM watchlist")
    return {r["customer_id"] for r in rows}


class RuleBasedScorer:
    info = ScorerInfo(
        method="rule_based_v2",
        label="관심도 점수 (규칙 기반)",
        is_probability=False,
        evidence="ASSUMPTION",
        note="가중치는 연구진 가정이며 검증되지 않았습니다. 가입확률이 아니며, 넛지의 효과(인과효과)를 뜻하지도 않습니다.",
    )

    def score(self, features: pd.DataFrame, interest_customers: set[str] | None = None) -> pd.DataFrame:
        interest_customers = interest_customers if interest_customers is not None else interest_signal_customers()
        df = features.copy()
        w = RULE_WEIGHTS
        df["s_idle"] = np.minimum(df["idle_funds"] / 30_000_000, 1.0) * w["idle_funds"]
        persist = df["long_term_idle"] if "long_term_idle" in df else False
        df["s_persist"] = pd.Series(persist, index=df.index).astype(float) * w["idle_persistence"]
        near = (df["days_to_next_maturity"].fillna(999) <= 60) | (df["matured_unclaimed"] > 0)
        df["s_maturity"] = near.astype(float) * w["maturity"]
        df["s_surge"] = (df["inflow_surge_ratio"] >= config.INFLOW_SURGE_RATIO).astype(float) * w["inflow_surge"]
        df["s_history"] = df["has_deposit_history"].astype(float) * w["deposit_history"]
        df["s_interest"] = df["customer_id"].isin(interest_customers).astype(float) * w["interest_signal"]
        df["score"] = df[list(COMPONENT_LABELS)].sum(axis=1).round(1)
        return df


def target_table(today: date, scorer=None) -> pd.DataFrame:
    """Scores plus the gating conditions used to decide whether a marketing nudge may be prepared.

    Score ranks customers; eligibility and marketing consent are hard conditions, not score points.
    """
    from services import customer_analysis  # local import (customer_analysis does not import scoring)

    scorer = scorer or get_scorer()
    df = scorer.score(customer_analysis.batch_features(today), interest_signal_customers())
    opt_out = {r["customer_id"] for r in database.query_all("SELECT customer_id FROM customer_preferences WHERE nudge_opt_out=1")}
    df["nudge_opt_out"] = df["customer_id"].isin(opt_out)
    df["has_trigger"] = (df["idle_funds"] >= config.MIN_IDLE_FUNDS_FOR_OFFER) | (df["days_to_next_maturity"].fillna(999) <= 60) \
        | (df["matured_unclaimed"] > 0)
    df["nudge_allowed"] = (df["marketing_consent"] == 1) & df["has_eligible_product"] & ~df["nudge_opt_out"] & df["has_trigger"]

    def why(r) -> str:
        parts = []
        if r["matured_unclaimed"] > 0:
            parts.append("만기 후 미재예치")
        elif r["days_to_next_maturity"] == r["days_to_next_maturity"] and r["days_to_next_maturity"] <= 60:
            parts.append(f"만기 D-{int(r['days_to_next_maturity'])}")
        if r["idle_funds"] >= config.MIN_IDLE_FUNDS_FOR_OFFER:
            parts.append(f"여유자금 {r['idle_funds'] / 1e4:,.0f}만" + (f"·{int(r['idle_months'])}개월 유지" if r.get("long_term_idle") else ""))
        if r["inflow_surge_ratio"] >= config.INFLOW_SURGE_RATIO:
            parts.append("목돈 유입")
        if r["s_interest"] > 0:
            parts.append("알림·관심 등록")
        return ", ".join(parts) or "-"

    def block(r) -> str:
        if r["marketing_consent"] != 1:
            return "마케팅 수신 미동의"
        if not r["has_eligible_product"]:
            return "가입 가능 상품 없음"
        if r["nudge_opt_out"]:
            return "고객이 맞춤 제안 해제"
        if not r["has_trigger"]:
            return "추천 계기 없음"
        return ""

    df["signals"] = df.apply(why, axis=1)
    df["block_reason"] = df.apply(block, axis=1)
    return df


class UpliftEstimator:
    """Placeholder for a future causal model of the nudge effect (treatment vs control).

    Not implemented: it needs response data from a randomised experiment with a hold-out group
    (the campaign function already stores treatment/control assignments for that purpose).
    """

    available = False
    note = "넛지 효과(Uplift) 추정은 통제군이 있는 실험 데이터가 확보된 뒤 연결합니다. 현재는 추정하지 않습니다."


class TrainedModelScorer:
    """Wraps a model trained in Phase 3. Requires matching feature columns."""

    def __init__(self, model, meta: dict):
        self.model = model
        self.meta = meta
        self.info = ScorerInfo(
            method=f"model:{meta.get('model_name', 'unknown')}",
            label=f"예측모형 가입확률 ({meta.get('model_name', '')})",
            is_probability=True,
            evidence="MODEL",
            note=f"학습 데이터: {meta.get('trained_on', '미기재')}. 데이터 출처·적용 가능성을 확인하세요.",
        )

    def score(self, features: pd.DataFrame, interest_customers: set[str] | None = None) -> pd.DataFrame:
        cols = self.meta["feature_columns"]
        missing = [c for c in cols if c not in features.columns]
        if missing:
            raise ValueError(f"모형 입력 변수 누락: {missing}")
        df = features.copy()
        df["score"] = (self.model.predict_proba(df[cols])[:, 1] * 100).round(1)
        return df


def get_scorer():
    model_path = config.MODELS_DIR / "propensity_model.joblib"
    meta_path = config.MODELS_DIR / "propensity_model.json"
    if model_path.exists() and meta_path.exists():
        try:
            import joblib

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("applicable_to_platform_features"):
                return TrainedModelScorer(joblib.load(model_path), meta)
        except Exception:  # fall back to the transparent baseline
            pass
    return RuleBasedScorer()
