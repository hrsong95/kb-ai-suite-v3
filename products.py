"""Time-deposit product catalogue, eligibility, comparison and interest calculation."""
from __future__ import annotations

import json

import pandas as pd

from core import config, database
from services import simulation


def list_products() -> pd.DataFrame:
    df = database.query_df("SELECT * FROM products ORDER BY product_id")
    df["conditions"] = df["preferential_conditions"].map(lambda s: json.loads(s or "[]"))
    return df


def get_product(product_id: str) -> dict | None:
    p = database.query_one("SELECT * FROM products WHERE product_id=?", (product_id,))
    if p:
        p["conditions"] = json.loads(p["preferential_conditions"] or "[]")
    return p


def product_terms(product_id: str) -> list[int]:
    rows = database.query_all("SELECT term_months FROM product_rates WHERE product_id=? ORDER BY term_months", (product_id,))
    return [r["term_months"] for r in rows]


def calc_interest(principal: float, annual_rate_pct: float, term_months: int, method: str = "simple",
                  tax_rate: float = config.INTEREST_TAX_RATE) -> dict:
    """Deposit interest. method: 'simple' (단리) or 'monthly_compound' (월복리)."""
    r = annual_rate_pct / 100
    if method == "monthly_compound":
        pre_tax = principal * ((1 + r / 12) ** term_months - 1)
    else:
        pre_tax = principal * r * term_months / 12
    tax = pre_tax * tax_rate
    return {
        "principal": principal, "rate": annual_rate_pct, "term_months": term_months, "method": method,
        "pre_tax_interest": round(pre_tax), "tax": round(tax), "after_tax_interest": round(pre_tax - tax),
        "maturity_amount": round(principal + pre_tax - tax),
    }


def eligibility(product: dict, customer: dict, amount: float, context: dict | None = None) -> tuple[bool, list[str]]:
    reasons = []
    age = int(customer["age"])
    if age < int(product["min_age"] or 0) or age > int(product["max_age"] or 200):
        reasons.append(f"가입 연령 조건 미충족 ({product['join_member']})")
    if amount < int(product["min_amount"] or 0):
        reasons.append(f"최소 가입금액 {int(product['min_amount']):,}원 미만")
    if product["max_amount"] and amount > int(product["max_amount"]):
        reasons.append(f"가입한도 {int(product['max_amount']):,}원 초과")
    return (len(reasons) == 0, reasons)


def applicable_bonuses(product: dict, customer: dict, context: dict | None = None) -> list[dict]:
    """Preferential-rate conditions the customer meets (or can meet by joining digitally)."""
    ctx = context or {}
    met = []
    for c in product["conditions"]:
        code = c["code"]
        ok, why = False, ""
        if code == "marketing_consent" and int(customer["marketing_consent"]) == 1:
            ok, why = True, "마케팅 정보 수신에 동의한 고객"
        elif code == "salary_transfer" and int(customer["salary_transfer"]) == 1:
            ok, why = True, "급여(연금) 이체 실적 보유"
        elif code == "digital_join" and customer["preferred_channel"] == "모바일":
            ok, why = True, "모바일 채널 이용 고객 (비대면 가입 시)"
        elif code == "maturity_rollover" and ctx.get("rollover"):
            ok, why = True, "만기 도래 예금 자금으로 재예치"
        elif code == "first_deposit" and not ctx.get("has_deposit_history", True):
            ok, why = True, "정기예금 가입 이력 없음"
        if ok:
            met.append({**c, "why": why})
    return met


def compare_for_customer(customer: dict, amount: float, term_months: int, context: dict | None = None,
                         step: int | None = None) -> pd.DataFrame:
    """All products for one term with the rate this customer could get. Sorted by applied rate."""
    rates = simulation.rates_at(step)
    rates = rates[rates["term_months"] == term_months]
    rows = []
    for _, r in rates.iterrows():
        p = get_product(r["product_id"])
        ok, why_not = eligibility(p, customer, amount, context)
        bonuses = applicable_bonuses(p, customer, context)
        bonus = round(sum(b["bonus"] for b in bonuses), 2)
        applied = round(float(r["base_rate"]) + bonus, 2)
        interest = calc_interest(amount, applied, term_months)
        rows.append({
            "product_id": p["product_id"], "상품명": p["product_name"], "가입방법": p["join_way"],
            "기본금리(%)": float(r["base_rate"]), "적용 가능 우대(%p)": bonus, "예상 적용금리(%)": applied,
            "최고금리(%)": float(r["max_rate"]), "세후 예상이자(원)": interest["after_tax_interest"],
            "가입 가능": "가능" if ok else "불가", "비고": " / ".join(why_not) if why_not else ", ".join(b["name"] for b in bonuses),
            "_eligible": ok, "_bonuses": bonuses,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["_eligible", "예상 적용금리(%)"], ascending=[False, False]).reset_index(drop=True)


def search_products(keyword: str = "", term_months: int | None = None, min_rate: float = 0.0, step: int | None = None) -> pd.DataFrame:
    rates = simulation.rates_at(step)
    prods = list_products()
    df = rates.merge(prods[["product_id", "join_way", "join_member", "min_amount", "description", "evidence_type"]], on="product_id")
    if keyword:
        k = keyword.strip()
        mask = df["product_name"].str.contains(k, case=False) | df["description"].str.contains(k, case=False) | df["join_member"].str.contains(k, case=False)
        df = df[mask]
    if term_months:
        df = df[df["term_months"] == term_months]
    df = df[df["base_rate"] >= min_rate]
    return df.sort_values(["term_months", "base_rate"], ascending=[True, False]).reset_index(drop=True)


def eligible_product_ids(customer_id: str, step: int | None = None) -> tuple[set[str], int]:
    """Products the customer can join now: age range and minimum amount <= reference amount.
    The maximum amount is not a blocker (the customer can deposit part of the funds)."""
    from services import customer_analysis  # local import keeps module dependencies one-way
    cust = customer_analysis.get_customer(customer_id)
    fs = customer_analysis.financial_summary(customer_id, simulation.sim_date(step))
    amount = customer_analysis.reference_amount(fs)
    ok = set()
    for _, p in list_products().iterrows():
        age = int(cust["age"])
        if int(p["min_age"] or 0) <= age <= int(p["max_age"] or 200) and amount >= int(p["min_amount"] or 0):
            ok.add(p["product_id"])
    return ok, amount


def best_rate(term_months: int, step: int | None = None, product_id: str | None = None,
              customer_id: str | None = None) -> tuple[str, str, float] | None:
    """(product_id, product_name, base_rate) of the highest base rate for a term.
    With customer_id, only products that customer is eligible for are considered."""
    df = simulation.rates_at(step)
    df = df[df["term_months"] == term_months]
    if product_id:
        df = df[df["product_id"] == product_id]
    if customer_id:
        ok, _ = eligible_product_ids(customer_id, step)
        df = df[df["product_id"].isin(ok)]
    if df.empty:
        return None
    r = df.sort_values("base_rate", ascending=False).iloc[0]
    return r["product_id"], r["product_name"], float(r["base_rate"])


# ------------------------------------------------------------------ watchlist
def add_watch(customer_id: str, product_id: str) -> None:
    """Register a watched product. Its current base rate becomes the baseline for rate-change alerts (version 3)."""
    from services import alerts  # local import: alerts imports this module

    term = alerts.watch_term(customer_id, product_id)
    rate = simulation.product_rate(product_id, term) if term else None
    database.execute(
        "INSERT OR IGNORE INTO watchlist (customer_id, product_id, created_at, sim_date, baseline_rate, term_months) VALUES (?,?,?,?,?,?)",
        (customer_id, product_id, database.now_str(), simulation.sim_date().isoformat(), rate, term),
    )


def remove_watch(customer_id: str, product_id: str) -> None:
    database.execute("DELETE FROM watchlist WHERE customer_id=? AND product_id=?", (customer_id, product_id))


def watchlist(customer_id: str) -> list[str]:
    return [r["product_id"] for r in database.query_all("SELECT product_id FROM watchlist WHERE customer_id=?", (customer_id,))]
