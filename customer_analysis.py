"""Customer financial-status analysis on synthetic data.

Idle funds rule (research assumption, shown on screen):
    idle funds = demand-deposit balance - (average monthly spending x EMERGENCY_RESERVE_MONTHS)
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from core import config, database


def list_customers() -> pd.DataFrame:
    return database.query_df("SELECT * FROM customers ORDER BY customer_id")


def get_customer(customer_id: str) -> dict | None:
    return database.query_one("SELECT * FROM customers WHERE customer_id=?", (customer_id,))


def get_accounts(customer_id: str) -> pd.DataFrame:
    return database.query_df("SELECT * FROM accounts WHERE customer_id=? ORDER BY account_type, maturity_date", (customer_id,))


def get_cashflows(customer_id: str) -> pd.DataFrame:
    return database.query_df("SELECT * FROM monthly_cashflows WHERE customer_id=? ORDER BY month", (customer_id,))


def _days_until(d: str, today: date) -> int | None:
    if not d:
        return None
    return (date.fromisoformat(d) - today).days


def financial_summary(customer_id: str, today: date) -> dict:
    acc = get_accounts(customer_id)
    cf = get_cashflows(customer_id)
    bal = lambda t: int(acc.loc[acc["account_type"] == t, "balance"].sum())
    demand, deposit, savings, loan = bal("입출금"), bal("정기예금"), bal("적금"), bal("대출")

    avg_in = float(cf["inflow"].mean()) if not cf.empty else 0.0
    avg_out = float(cf["outflow"].mean()) if not cf.empty else 0.0
    prior_in = float(cf["inflow"].iloc[:-1].mean()) if len(cf) > 1 else avg_in
    last_in = float(cf["inflow"].iloc[-1]) if not cf.empty else 0.0
    surge_ratio = last_in / prior_in if prior_in > 0 else 0.0

    reserve = avg_out * config.EMERGENCY_RESERVE_MONTHS
    idle = max(0.0, demand - reserve)
    idle_months = idle_persistence_months(cf, reserve)
    savings_rate = (1 - avg_out / avg_in) if avg_in > 0 else 0.0

    deposits = acc[acc["account_type"] == "정기예금"].copy()
    deposits["days_to_maturity"] = deposits["maturity_date"].map(lambda d: _days_until(d, today))
    active = deposits[deposits["days_to_maturity"].fillna(-1) >= 0]
    matured = deposits[deposits["days_to_maturity"].fillna(0) < 0]
    maturing_60 = active[active["days_to_maturity"] <= 60]

    return {
        "customer_id": customer_id,
        "demand_balance": demand,
        "deposit_balance": int(active["balance"].sum()),
        "matured_unclaimed": int(matured["balance"].sum()),  # matured during the simulation, not yet re-deposited
        "savings_balance": savings,
        "loan_balance": loan,
        "total_assets": demand + deposit + savings,
        "net_assets": demand + deposit + savings - loan,
        "avg_inflow": avg_in,
        "avg_outflow": avg_out,
        "last_inflow": last_in,
        "inflow_surge_ratio": surge_ratio,
        "emergency_reserve": reserve,
        "idle_funds": idle,
        "idle_months": idle_months,
        "long_term_idle": idle >= config.MIN_IDLE_FUNDS_FOR_OFFER and idle_months >= config.IDLE_PERSIST_MONTHS,
        "savings_rate": savings_rate,
        "maturing_60_amount": int(maturing_60["balance"].sum()),
        "maturing_deposits": active.sort_values("days_to_maturity").to_dict("records"),
        "matured_deposits": matured.to_dict("records"),
        "has_deposit_history": bool(len(deposits) > 0),
    }


def idle_persistence_months(cf: pd.DataFrame, reserve: float) -> int:
    """Consecutive most-recent months in which the month-end demand balance exceeded
    (emergency reserve + minimum idle amount). Measures how long idle money has been left unused."""
    if cf.empty or "end_balance" not in cf:
        return 0
    n = 0
    for bal in reversed(cf["end_balance"].fillna(0).tolist()):
        if bal - reserve >= config.MIN_IDLE_FUNDS_FOR_OFFER:
            n += 1
        else:
            break
    return n


def financial_needs(customer_id: str, today: date) -> list[dict]:
    """Rule-based needs analysis used by both screens (transparent rules, not a model)."""
    from services import preferences  # local import: preferences -> simulation -> database only

    fs = financial_summary(customer_id, today)
    prefs = preferences.get(customer_id)
    needs = []
    if fs["matured_unclaimed"] > 0:
        needs.append({"need": "만기 자금 재예치", "detail": f"만기 후 재예치되지 않은 예금 {fs['matured_unclaimed']:,}원", "priority": 1})
    near = [d for d in fs["maturing_deposits"] if d["days_to_maturity"] <= 60]
    if near:
        d = near[0]
        needs.append({"need": "만기 예정 예금 관리", "detail": f"{d['maturity_date']} 만기 {int(d['balance']):,}원 (D-{d['days_to_maturity']})", "priority": 1})
    if fs["long_term_idle"]:
        needs.append({"need": "장기 유휴자금 운용", "detail": f"여유자금 약 {round(fs['idle_funds']):,}원이 최근 {fs['idle_months']}개월 연속 입출금 계좌에 머묾", "priority": 2})
    elif fs["idle_funds"] >= config.MIN_IDLE_FUNDS_FOR_OFFER:
        needs.append({"need": "여유자금 운용", "detail": f"여유자금 약 {round(fs['idle_funds']):,}원 (유지 {fs['idle_months']}개월)", "priority": 3})
    if fs["inflow_surge_ratio"] >= config.INFLOW_SURGE_RATIO:
        needs.append({"need": "목돈 유입 관리", "detail": f"최근 1개월 입금이 직전 평균의 {fs['inflow_surge_ratio']:.1f}배", "priority": 2})
    if prefs["planned_use_amount"]:
        needs.append({"need": "예정 지출 대비 유동성 확보", "detail": f"{prefs['planned_use_months']}개월 후 {prefs['planned_use_amount']:,}원 사용 예정", "priority": 2})
    if fs["avg_inflow"] > 0 and fs["savings_rate"] >= 0.3:
        needs.append({"need": "저축 여력 높음", "detail": f"월평균 저축률 약 {fs['savings_rate'] * 100:.0f}% (입금 대비 지출 차이)", "priority": 3})
    if fs["avg_outflow"] >= fs["avg_inflow"] > 0:
        needs.append({"need": "지출 관리 필요", "detail": "월평균 지출이 입금과 같거나 많음", "priority": 2})
    if fs["loan_balance"] > 0:
        needs.append({"need": "대출 보유 고려", "detail": f"대출 잔액 {fs['loan_balance']:,}원 — 예금 가입과 상환 우선순위 비교 필요", "priority": 3})
    if not needs:
        needs.append({"need": "특이 니즈 없음", "detail": "여유자금·만기 도래 등 정기예금 관련 신호가 뚜렷하지 않음", "priority": 9})
    return sorted(needs, key=lambda x: x["priority"])


def reference_amount(fs: dict, floor: int = 1_000_000) -> int:
    """Amount the customer could plausibly place in a deposit now (idle + matured + maturing within 60 days),
    rounded down to 1,000,000 KRW. Used for eligibility (min. amount) and interest examples."""
    raw = fs["idle_funds"] + fs["matured_unclaimed"] + fs["maturing_60_amount"]
    return max(floor, int(raw // 1_000_000 * 1_000_000))


def idle_funds_explanation(fs: dict) -> list[dict]:
    """Step-by-step explanation of the idle-funds calculation for display."""
    return [
        {"항목": "입출금 계좌 잔액", "금액": fs["demand_balance"], "근거": "SYNTHETIC"},
        {"항목": "월평균 지출 (최근 6개월)", "금액": round(fs["avg_outflow"]), "근거": "SYNTHETIC"},
        {"항목": f"비상자금 (월지출 × {config.EMERGENCY_RESERVE_MONTHS}개월)", "금액": round(fs["emergency_reserve"]), "근거": "ASSUMPTION"},
        {"항목": "여유자금 (잔액 − 비상자금)", "금액": round(fs["idle_funds"]), "근거": "ASSUMPTION"},
        {"항목": "60일 내 만기 도래 정기예금", "금액": fs["maturing_60_amount"], "근거": "SYNTHETIC"},
        {"항목": "시뮬레이션 중 만기 도래 후 미재예치 금액", "금액": fs["matured_unclaimed"], "근거": "SYNTHETIC"},
    ]


def batch_features(today: date) -> pd.DataFrame:
    """Vectorised features for all customers (used by targeting and scoring)."""
    cust = list_customers()
    acc = database.query_df("SELECT customer_id, account_type, balance, maturity_date FROM accounts")
    cf = database.query_df("SELECT customer_id, month, inflow, outflow, end_balance FROM monthly_cashflows ORDER BY month")

    demand = acc[acc["account_type"] == "입출금"].groupby("customer_id")["balance"].sum()
    dep = acc[acc["account_type"] == "정기예금"].copy()
    dep["days"] = dep["maturity_date"].map(lambda d: _days_until(d, today))
    active = dep[dep["days"] >= 0]
    deposit_total = active.groupby("customer_id")["balance"].sum()
    near = active[active["days"] <= 60]
    maturing_60 = near.groupby("customer_id")["balance"].sum()
    next_maturity = active.groupby("customer_id")["days"].min()
    matured = dep[dep["days"] < 0].groupby("customer_id")["balance"].sum()
    has_history = dep.groupby("customer_id").size()
    loans = acc[acc["account_type"] == "대출"].groupby("customer_id")["balance"].sum()

    avg_out = cf.groupby("customer_id")["outflow"].mean()
    last_month = cf["month"].max()
    last_in = cf[cf["month"] == last_month].set_index("customer_id")["inflow"]
    prior_in = cf[cf["month"] != last_month].groupby("customer_id")["inflow"].mean()

    df = cust.copy()
    cid = df["customer_id"]
    df["demand_balance"] = cid.map(demand).fillna(0)
    df["deposit_balance"] = cid.map(deposit_total).fillna(0)
    df["loan_balance"] = cid.map(loans).fillna(0)
    df["avg_outflow"] = cid.map(avg_out).fillna(0)
    df["emergency_reserve"] = df["avg_outflow"] * config.EMERGENCY_RESERVE_MONTHS
    df["idle_funds"] = (df["demand_balance"] - df["emergency_reserve"]).clip(lower=0)
    df["maturing_60_amount"] = cid.map(maturing_60).fillna(0)
    df["days_to_next_maturity"] = cid.map(next_maturity)
    df["matured_unclaimed"] = cid.map(matured).fillna(0)
    df["has_deposit_history"] = cid.map(has_history).fillna(0) > 0
    df["inflow_surge_ratio"] = (cid.map(last_in) / cid.map(prior_in)).fillna(0).round(2)
    df["investable_amount"] = df["idle_funds"] + df["maturing_60_amount"] + df["matured_unclaimed"]
    reserve = dict(zip(df["customer_id"], df["emergency_reserve"]))
    idle_months = {c: idle_persistence_months(g, reserve.get(c, 0)) for c, g in cf.groupby("customer_id")}
    df["idle_months"] = cid.map(idle_months).fillna(0).astype(int)
    df["long_term_idle"] = (df["idle_funds"] >= config.MIN_IDLE_FUNDS_FOR_OFFER) & (df["idle_months"] >= config.IDLE_PERSIST_MONTHS)
    # at least one product the customer can join (age range, minimum amount <= investable amount)
    prods = database.query_df("SELECT min_amount, min_age, max_age FROM products")
    ref = df["investable_amount"].clip(lower=1_000_000)
    eligible = pd.Series(False, index=df.index)
    for _, p in prods.iterrows():
        eligible |= (df["age"] >= (p["min_age"] or 0)) & (df["age"] <= (p["max_age"] or 200)) & (ref >= (p["min_amount"] or 0))
    df["has_eligible_product"] = eligible
    return df
