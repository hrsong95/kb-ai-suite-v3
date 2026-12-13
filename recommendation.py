"""Rule-based, explainable time-deposit recommendation.

This is a transparent baseline (not a trained model). Every reason carries an evidence type so the
staff screen can show where each statement comes from.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from core import config
from services import customer_analysis, preferences, products, simulation


@dataclass
class Recommendation:
    customer_id: str
    available: bool
    trigger_type: str = "none"      # maturity | matured | idle_funds | inflow_surge | none
    trigger_key: str = ""           # dedupe key (e.g. account id)
    product_id: str = ""
    product_name: str = ""
    term_months: int = 12
    amount: int = 0
    base_rate: float = 0.0
    bonus: float = 0.0
    applied_rate: float = 0.0
    pre_tax_interest: int = 0
    tax: int = 0
    after_tax_interest: int = 0
    planned_reserve: int = 0        # money kept liquid for the customer's spending plan
    bonuses: list = field(default_factory=list)
    reasons: list = field(default_factory=list)   # [{"text":..., "evidence":...}]
    blocked_reasons: list = field(default_factory=list)
    alternatives: list = field(default_factory=list)
    notes: list = field(default_factory=list)     # liquidity / early-termination cautions (always shown)
    preferences: dict = field(default_factory=dict)

    def trigger_label(self) -> str:
        return {
            "maturity": "정기예금 만기 도래", "matured": "만기 후 미재예치 자금", "idle_funds": "입출금 여유자금",
            "inflow_surge": "최근 목돈 유입", "none": "해당 없음",
        }.get(self.trigger_type, self.trigger_type)


def _floor_unit(x: float, unit: int = 1_000_000) -> int:
    return int(x // unit * unit)


def early_termination_rate(base_rate: float, elapsed_months: float) -> float:
    """Early-termination rate of the VIRTUAL products (research assumption, config.EARLY_TERMINATION_SCHEDULE)."""
    if elapsed_months < 1:
        return config.EARLY_TERMINATION_FLAT_RATE
    mult = 0.0
    for lower, m in config.EARLY_TERMINATION_SCHEDULE:
        if elapsed_months >= lower:
            mult = m
    return round(base_rate * mult, 2)


def early_termination_example(amount: int, base_rate: float, term_months: int) -> list[dict]:
    """Interest if the deposit is closed early, at a few elapsed points (simple interest, after 15.4% tax)."""
    rows = []
    for elapsed in sorted({1, 3, max(1, term_months // 2)}):
        if elapsed >= term_months:
            continue
        rate = early_termination_rate(base_rate, elapsed)
        calc = products.calc_interest(amount, rate, elapsed)
        rows.append({"해지 시점": f"{elapsed}개월 후", "적용 이율(%)": rate, "세후 이자(원)": calc["after_tax_interest"]})
    full = products.calc_interest(amount, base_rate, term_months)
    rows.append({"해지 시점": f"만기 ({term_months}개월)", "적용 이율(%)": base_rate, "세후 이자(원)": full["after_tax_interest"]})
    return rows


def recommend_for_customer(customer_id: str, step: int | None = None, term_override: int | None = None,
                           amount_override: int | None = None) -> Recommendation:
    """Explainable recommendation. Reads the customer's saved preferences (term, spending plan).

    term_override / amount_override answer "what if" questions without changing saved preferences.
    """
    step = simulation.get_sim_state()["step"] if step is None else step
    today = simulation.sim_date(step)
    cust = customer_analysis.get_customer(customer_id)
    fs = customer_analysis.financial_summary(customer_id, today)
    prefs = preferences.get(customer_id)
    rec = Recommendation(customer_id=customer_id, available=False, preferences=prefs)

    reasons = []
    context = {"has_deposit_history": fs["has_deposit_history"], "rollover": False}
    term = int(term_override or prefs["preferred_term"])

    # 1) Choose the trigger and the amount (priority: matured > maturing > inflow surge > idle funds)
    near = [d for d in fs["maturing_deposits"] if d["days_to_maturity"] is not None and d["days_to_maturity"] <= 60]
    if fs["matured_deposits"]:
        d = fs["matured_deposits"][0]
        rec.trigger_type, rec.trigger_key = "matured", f"matured:{d['account_id']}"
        amount = int(d["balance"])
        if not term_override and not prefs["has_saved"]:
            term = int(d["term_months"] or term)
        context["rollover"] = True
        reasons.append({"text": f"보유 정기예금 {amount:,}원이 시뮬레이션 기준일 이전에 만기되어 재예치되지 않은 상태입니다.", "evidence": "SYNTHETIC"})
    elif near:
        d = near[0]
        rec.trigger_type, rec.trigger_key = "maturity", f"maturity:{d['account_id']}"
        amount = int(d["balance"])
        if not term_override and not prefs["has_saved"]:
            term = int(d["term_months"] or term)
        context["rollover"] = True
        reasons.append({"text": f"보유 정기예금 {amount:,}원이 {d['days_to_maturity']}일 후({d['maturity_date']}) 만기 예정입니다.", "evidence": "SYNTHETIC"})
    elif fs["inflow_surge_ratio"] >= config.INFLOW_SURGE_RATIO and fs["idle_funds"] >= config.MIN_IDLE_FUNDS_FOR_OFFER:
        rec.trigger_type, rec.trigger_key = "inflow_surge", "inflow_surge:2026-11"
        amount = _floor_unit(fs["idle_funds"])
        reasons.append({"text": f"최근 1개월 입금액이 직전 5개월 평균의 {fs['inflow_surge_ratio']:.1f}배로 증가했습니다.", "evidence": "SYNTHETIC"})
        reasons.append({"text": f"비상자금(월지출 {config.EMERGENCY_RESERVE_MONTHS}개월분)을 제외한 여유자금은 약 {amount:,}원입니다.", "evidence": "ASSUMPTION"})
    elif fs["idle_funds"] >= config.MIN_IDLE_FUNDS_FOR_OFFER:
        rec.trigger_type, rec.trigger_key = "idle_funds", "idle_funds"
        amount = _floor_unit(fs["idle_funds"])
        reasons.append({"text": f"입출금 계좌 잔액 {fs['demand_balance']:,}원 중 비상자금(월지출 {config.EMERGENCY_RESERVE_MONTHS}개월분 약 {round(fs['emergency_reserve']):,}원)을 제외한 여유자금이 약 {amount:,}원입니다.", "evidence": "ASSUMPTION"})
        if fs["idle_months"] >= config.IDLE_PERSIST_MONTHS:
            reasons.append({"text": f"이 여유자금은 최근 {fs['idle_months']}개월 연속 입출금 계좌에 머물러 있었습니다 (월말 잔액 기준).", "evidence": "SYNTHETIC"})
    else:
        rec.blocked_reasons.append(f"여유자금이 기준({config.MIN_IDLE_FUNDS_FOR_OFFER:,}원) 미만이고 만기 도래 예금이 없습니다.")
        return rec

    available_terms = sorted({t for pid in products.list_products()["product_id"] for t in products.product_terms(pid)})
    if term not in available_terms:
        term = 12

    # Spending plan: money needed before maturity stays liquid (customer-stated preference)
    notes = []
    if prefs["planned_use_amount"] and prefs["planned_use_months"] < term:
        reserve_plan = min(amount, prefs["planned_use_amount"])
        amount = _floor_unit(amount - reserve_plan)
        rec.planned_reserve = int(reserve_plan)
        reasons.append({"text": f"{prefs['planned_use_months']}개월 후 사용 예정인 {prefs['planned_use_amount']:,}원은 만기({term}개월) 전에 필요하므로 예치금액에서 제외했습니다.", "evidence": "SYNTHETIC"})
    elif prefs["planned_use_amount"]:
        notes.append(f"예정 지출 시점({prefs['planned_use_months']}개월 후)이 만기({term}개월) 이후라서 예치금액에서 제외하지 않았습니다. 만기 후 자금을 사용할 수 있어요.")
    if amount_override:
        amount = int(amount_override)
    if amount <= 0:
        rec.blocked_reasons.append("예정 지출을 제외하면 예치할 수 있는 금액이 남지 않습니다." if rec.planned_reserve else "추천 금액을 산정할 수 없습니다.")
        return rec

    # 2) Compare products for the term and pick the best eligible one
    cmp = products.compare_for_customer(cust, amount, term, context, step)
    eligible = cmp[cmp["_eligible"]] if not cmp.empty else cmp
    if eligible.empty:
        rec.blocked_reasons.append("가입 조건을 충족하는 상품이 없습니다.")
        return rec
    best = eligible.iloc[0]
    rec.available = True
    rec.product_id, rec.product_name = best["product_id"], best["상품명"]
    rec.term_months, rec.amount = term, amount
    rec.base_rate, rec.bonus, rec.applied_rate = float(best["기본금리(%)"]), float(best["적용 가능 우대(%p)"]), float(best["예상 적용금리(%)"])
    calc = products.calc_interest(amount, rec.applied_rate, term)
    rec.pre_tax_interest, rec.tax, rec.after_tax_interest = calc["pre_tax_interest"], calc["tax"], calc["after_tax_interest"]
    rec.bonuses = best["_bonuses"]
    rec.alternatives = eligible.iloc[1:3][["상품명", "예상 적용금리(%)", "세후 예상이자(원)"]].to_dict("records")

    term_src = "요청하신" if term_override else ("고객이 설정한" if prefs["preferred_term_source"] == "고객 설정" else "선호")
    reasons.append({"text": f"{term_src} 기간 {term}개월 기준, 가입 가능한 상품 중 예상 적용금리가 가장 높습니다 (기본 {rec.base_rate:.2f}% + 우대 {rec.bonus:.2f}%p, 시뮬레이션 {step}주차 금리).", "evidence": "SYNTHETIC"})
    for b in rec.bonuses:
        reasons.append({"text": f"우대조건 충족 가능: {b['name']} (+{b['bonus']:.2f}%p) — {b['why']}", "evidence": "SYNTHETIC"})
    reasons.append({"text": f"{amount:,}원을 {term}개월 예치 시 세후 예상이자 약 {rec.after_tax_interest:,}원 (단리, 이자소득세 15.4% 반영).", "evidence": "SYNTHETIC"})
    if cust["risk_profile"] in ("안정형", "안정추구형"):
        reasons.append({"text": f"투자성향 '{cust['risk_profile']}' 고객으로 원금 손실 위험이 낮은 예금 상품이 적합합니다.", "evidence": "SYNTHETIC"})
    rec.reasons = reasons

    # Liquidity / early-termination cautions
    if rec.trigger_type in ("idle_funds", "inflow_surge"):
        remaining = fs["demand_balance"] - amount
        notes.append(f"예치 후 입출금 계좌에는 약 {remaining:,}원이 남습니다 (비상자금 {round(fs['emergency_reserve']):,}원 포함).")
    et = early_termination_rate(rec.base_rate, term / 2)
    notes.append(f"만기 전에 해지하면 약정금리 대신 중도해지 이율이 적용돼 이자가 크게 줄어듭니다 (예: {term // 2 or 1}개월 경과 시 연 {et:.2f}%, 가상 상품 기준).")
    notes.append("정기예금은 만기까지 자금이 묶이므로 생활비·비상자금은 입출금 계좌에 남겨 두는 것이 좋습니다.")
    rec.notes = notes
    return rec
