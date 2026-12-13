"""'오늘의 맞춤 금융 제안' — proactive, personalised proposals on the customer AI main screen (version 3).

A proposal is always an existing notification of this customer that carries a concrete deposit proposal:

  * bank nudges (source 'bank_nudge'): drafted by staff or by the weekly scan, shown only after marketing consent
    and staff approval (enforced in services/nudges.py);
  * alerts the customer asked for (source 'customer_request'): rate condition met, better product, watched product
    rate change, deposit maturity D-n.

Nothing is invented: a customer without such a notification gets an empty list. Figures come from the nudge record
(fixed when it was approved) or from the recommendation / comparison / interest functions at the notification's
virtual date — never from the LLM.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from core import config, database
from core.utils import fmt_krw_short
from services import alerts, customer_analysis, preferences, products, responses, simulation
from services.recommendation import early_termination_example, recommend_for_customer

DETAIL_QUESTION = "이 제안에 대해 자세히 알려줘"


@dataclass
class Proposal:
    notification_id: int
    customer_id: str
    customer_name: str
    source_type: str                 # bank_nudge | customer_request
    nudge_type: str                  # idle_funds | maturity | rate_change | staff_initiated
    nudge_id: int | None
    rule_id: int | None
    category: str
    title: str
    reason: str                      # why this proposal appeared (넛지 발생 사유)
    product_id: str | None = None
    product_name: str = ""
    amount: int = 0
    term_months: int = 12
    base_rate: float = 0.0
    bonus: float = 0.0
    applied_rate: float = 0.0
    pre_tax_interest: int = 0
    tax: int = 0
    after_tax_interest: int = 0
    reasons: list = field(default_factory=list)   # recommendation reasons (text)
    notes: list = field(default_factory=list)     # liquidity / early termination / eligibility notes
    sim_date: str = ""               # when the proposal occurred (virtual date)
    calc_date: str = ""              # virtual date of the rates used for the figures
    is_read: bool = False
    done: set = field(default_factory=set)

    @property
    def has_product(self) -> bool:
        return bool(self.product_id)

    @property
    def is_bank(self) -> bool:
        return self.source_type == "bank_nudge"

    @property
    def headline(self) -> str:
        return f"{self.customer_name} 고객님을 위한 맞춤 금융 제안" if self.is_bank else f"{self.customer_name} 고객님이 요청하신 알림"

    @property
    def type_label(self) -> str:
        return alerts.NUDGE_TYPES.get(self.nudge_type, "")

    @property
    def origin_label(self) -> str:
        if not self.is_bank:
            return "요청하신 조건 알림"
        return "직원이 작성·승인" if self.nudge_type == "staff_initiated" else "자동 탐지 · 직원 승인"

    @property
    def basis(self) -> str:
        if self.is_bank:
            return f"직원 승인 시점({self.calc_date}) 시뮬레이션 금리 기준 · 단리 · 세후(15.4%)"
        return f"현재 가상일({self.calc_date}) 시뮬레이션 금리 기준 · 단리 · 세후(15.4%)"

    @property
    def group_key(self) -> str:
        """Newer alerts of the same request replace older ones on the main screen."""
        if self.is_bank:
            return f"nudge:{self.nudge_id}"
        return f"{self.category}:{self.rule_id or ''}:{self.product_id or ''}"


# ------------------------------------------------------------------ helpers
def _first_paragraph(body: str) -> str:
    return (body or "").split("\n\n")[0].strip()


def _nudge_reason(nudge: dict, cust: dict) -> str:
    created = date.fromisoformat(nudge["created_sim_date"])
    trig = nudge["trigger_type"]
    r = nudge["reasons"]
    if trig == "idle_funds":
        fs = customer_analysis.financial_summary(nudge["customer_id"], created)
        txt = (f"최근 {fs['idle_months']}개월간 입출금 계좌에 여유자금 약 {fmt_krw_short(fs['idle_funds'])}이 유지되고 있어요. "
               "당분간 사용 계획이 없는 자금은 정기예금으로 운용하는 것을 고려해 보세요.")
        if r.get("planned_reserve"):
            txt += f" 곧 쓰실 예정인 {fmt_krw_short(r['planned_reserve'])}은 제외하고 계산했어요."
        return txt
    if trig in ("maturity", "matured"):
        acc = (nudge.get("trigger_key") or "").split(":", 1)[-1]
        a = database.query_one("SELECT * FROM accounts WHERE account_id=?", (acc,))
        if a:
            days = (date.fromisoformat(a["maturity_date"]) - created).days
            if trig == "maturity":
                return (f"보유하신 정기예금 {fmt_krw_short(a['balance'])}이 {a['maturity_date']}에 만기 예정이에요 (제안일 기준 D-{days}). "
                        "만기 자금의 재예치와 다른 상품을 비교해 보세요.")
            return (f"{a['maturity_date']}에 만기된 정기예금 {fmt_krw_short(a['balance'])}이 아직 재예치되지 않았어요. "
                    "만기 자금을 어떻게 운용할지 비교해 보세요.")
    if trig == "inflow_surge":
        return "최근 입출금 계좌에 평소보다 큰 금액이 들어왔어요. 당분간 쓰지 않을 목돈이라면 정기예금으로 운용하는 것을 고려해 보세요."
    first = (r.get("reasons") or [{}])[0].get("text", "")
    return first or "고객님의 금융 현황을 바탕으로 정기예금을 제안드려요."


def _from_nudge(n: dict, cust: dict) -> Proposal | None:
    nu = database.query_one("SELECT * FROM nudges WHERE nudge_id=?", (n["related_id"],))
    if not nu or nu["status"] != "delivered":
        return None
    import json
    nu["reasons"] = json.loads(nu["reasons_json"] or "{}")
    r = nu["reasons"]
    calc = products.calc_interest(nu["amount"], nu["applied_rate"], nu["term_months"])
    return Proposal(
        notification_id=n["notification_id"], customer_id=n["customer_id"], customer_name=cust["name"], source_type="bank_nudge",
        nudge_type=alerts.nudge_type_of_nudge(nu), nudge_id=nu["nudge_id"], rule_id=None, category=n["category"], title=n["title"],
        reason=_nudge_reason(nu, cust), product_id=nu["product_id"], product_name=r.get("product_name", ""), amount=int(nu["amount"]),
        term_months=int(nu["term_months"]), base_rate=float(r.get("base_rate", 0)), bonus=float(r.get("bonus", 0)),
        applied_rate=float(nu["applied_rate"]), pre_tax_interest=int(r.get("pre_tax_interest") or calc["pre_tax_interest"]),
        tax=int(r.get("tax") or calc["tax"]), after_tax_interest=int(r.get("after_tax_interest") or calc["after_tax_interest"]),
        reasons=[x["text"] for x in r.get("reasons", [])], notes=list(r.get("notes", [])), sim_date=n["sim_date"],
        calc_date=nu["created_sim_date"], is_read=bool(n["is_read"]))


def _alert_term(n: dict) -> int:
    if n["category"] == "watch_rate":
        parts = (n.get("dedupe_key") or "").split(":")
        if len(parts) > 2 and parts[2].isdigit():
            return int(parts[2])
        return alerts.watch_term(n["customer_id"], n["product_id"]) or 12
    rule = database.query_one("SELECT term_months FROM alert_rules WHERE rule_id=?", (n["related_id"],)) if n["related_id"] else None
    return int(rule["term_months"]) if rule and rule["term_months"] else preferences.get(n["customer_id"])["preferred_term"]


def _from_alert(n: dict, cust: dict) -> Proposal:
    """Alerts the customer asked for: the figures are recomputed at the current virtual date (the customer decides now);
    the rate at the time of the alert stays in the reason text."""
    step = simulation.get_sim_state()["step"]
    when = simulation.sim_date(step)
    p = Proposal(notification_id=n["notification_id"], customer_id=n["customer_id"], customer_name=cust["name"],
                 source_type="customer_request", nudge_type=alerts.nudge_type(n), nudge_id=None,
                 rule_id=n["related_id"] if n["category"] != "watch_rate" else None, category=n["category"], title=n["title"],
                 reason=_first_paragraph(n["body"]), sim_date=n["sim_date"], calc_date=when.isoformat(),
                 is_read=bool(n["is_read"]))
    if n["category"] == "maturity_alert":  # re-deposit proposal from the recommendation engine at that date
        rec = recommend_for_customer(n["customer_id"], step)
        if rec.available:
            p.product_id, p.product_name, p.amount, p.term_months = rec.product_id, rec.product_name, rec.amount, rec.term_months
            p.base_rate, p.bonus, p.applied_rate = rec.base_rate, rec.bonus, rec.applied_rate
            p.pre_tax_interest, p.tax, p.after_tax_interest = rec.pre_tax_interest, rec.tax, rec.after_tax_interest
            p.reasons, p.notes = [r["text"] for r in rec.reasons], list(rec.notes)
        return p
    if not n["product_id"]:
        return p
    term = _alert_term(n)
    fs = customer_analysis.financial_summary(n["customer_id"], when)
    amount = customer_analysis.reference_amount(fs)
    cmp = products.compare_for_customer(cust, amount, term, {"has_deposit_history": fs["has_deposit_history"]}, step)
    row = cmp[cmp["product_id"] == n["product_id"]] if not cmp.empty else cmp
    if row.empty:
        return p
    row = row.iloc[0]
    calc = products.calc_interest(amount, float(row["예상 적용금리(%)"]), term)
    p.product_id, p.product_name, p.amount, p.term_months = n["product_id"], row["상품명"], amount, term
    p.base_rate, p.bonus, p.applied_rate = float(row["기본금리(%)"]), float(row["적용 가능 우대(%p)"]), float(row["예상 적용금리(%)"])
    p.pre_tax_interest, p.tax, p.after_tax_interest = calc["pre_tax_interest"], calc["tax"], calc["after_tax_interest"]
    p.reasons = [f"요청하신 조건에 따라 알려드린 상품이에요 ({alerts.CATEGORY_LABELS.get(n['category'], '알림')}).",
                 f"예치금액은 여유자금 추정액 기준 {fmt_krw_short(amount)}으로 계산했어요."]
    if row["적용 가능 우대(%p)"]:
        p.reasons.append(f"지금 충족 가능한 우대조건: {row['비고']} (+{row['적용 가능 우대(%p)']:.2f}%p)")
    if not row["_eligible"]:
        p.notes.append(f"가입 조건 확인이 필요해요: {row['비고']}")
    p.notes.append("만기 전에 해지하면 약정금리 대신 중도해지 이율이 적용돼 이자가 줄어들어요.")
    return p


# ------------------------------------------------------------------ public API
def build(n: dict) -> Proposal | None:
    cust = customer_analysis.get_customer(n["customer_id"])
    p = _from_nudge(n, cust) if n["category"] == "nudge" else _from_alert(n, cust)
    if p:
        p.done = responses.done_actions(n["notification_id"])
    return p


def get(notification_id: int, customer_id: str) -> Proposal | None:
    """One proposal of this customer (None for another customer's notification)."""
    n = alerts.get_notification(notification_id)
    if not n or n["customer_id"] != customer_id:
        return None
    return build(n)


def hidden_reason(p: Proposal, today: date | None = None) -> str | None:
    """Why a proposal is not shown on the main screen (None = shown)."""
    today = today or simulation.sim_date()
    if (today - date.fromisoformat(p.sim_date)).days > config.PROPOSAL_VALID_DAYS:
        return "기간 경과"
    if p.done & {"declined", "alert_off"}:
        return "거절·해제"
    until = responses.snoozed_until(p.notification_id)
    if until and today < until:
        return "나중에 보기"
    if p.is_bank:
        cust = customer_analysis.get_customer(p.customer_id)
        if not int(cust["marketing_consent"]) or preferences.get(p.customer_id)["nudge_opt_out"]:
            return "맞춤 제안 수신 해제·미동의"
    if not p.has_product and p.category != "maturity_alert":
        return "상품 정보 없음"
    return None


def active(customer_id: str, today: date | None = None) -> list[Proposal]:
    """Proposals to show on the main screen: newest unread first. Empty if there is no valid proposal."""
    out, seen = [], set()
    for n in alerts.notifications(customer_id):          # newest first
        p = build(n)
        if not p or p.group_key in seen:
            continue
        seen.add(p.group_key)
        if hidden_reason(p, today) is None:
            out.append(p)
    out.sort(key=lambda p: (p.is_read, -p.notification_id))
    return out


def follow_up_questions(p: Proposal) -> list[str]:
    """Example follow-up questions for this proposal (amounts and terms taken from the proposal)."""
    qs = ["왜 이 상품을 추천한 거야?"]
    if p.has_product and p.amount:
        unit = 10_000_000 if p.amount >= 20_000_000 else 1_000_000
        alt = max(1_000_000, (p.amount // 2) // unit * unit)
        if alt != p.amount:
            qs.append(f"{fmt_krw_short(p.amount)} 말고 {fmt_krw_short(alt)}만 예치하면 이자가 얼마야?")
        alt_term = 6 if p.term_months != 6 else 12
        qs.append(f"{p.term_months}개월 말고 {alt_term}개월 상품도 있어?")
    qs += ["중간에 돈이 필요하면 어떻게 해?", "지금보다 금리가 더 오르면 알려줘."]
    return qs


def to_dict(p: Proposal) -> dict:
    """Facts of the proposal for the assistant (LLM tool result / demo answers)."""
    d = {"알림ID": p.notification_id, "넛지ID": p.nudge_id, "구분": "은행 맞춤 제안 (직원 승인)" if p.is_bank else "고객 요청 알림",
         "넛지 유형": p.type_label, "제목": p.title, "발생 사유": p.reason, "발생일(가상)": p.sim_date}
    if p.has_product:
        d.update({"상품ID": p.product_id, "상품명": p.product_name, "예치금액(원)": p.amount, "기간(개월)": p.term_months,
                  "기본금리(%)": p.base_rate, "우대금리(%p)": p.bonus, "적용금리(%)": p.applied_rate, "세전 이자(원)": p.pre_tax_interest,
                  "이자소득세(원)": p.tax, "세후 이자(원)": p.after_tax_interest, "추천 이유": p.reasons, "유의사항": p.notes,
                  "중도해지 시 예시": early_termination_example(p.amount, p.base_rate, p.term_months),
                  "현재 기본금리(%)": simulation.product_rate(p.product_id, p.term_months)})
    return d


def context_prompt(p: Proposal) -> str:
    """Extra system-prompt section when the customer consults the AI about a proposal."""
    lines = [f"\n현재 상담 중인 맞춤 제안 (알림ID {p.notification_id}, {p.type_label}, {'은행 맞춤 제안' if p.is_bank else '고객 요청 알림'})",
             f"- 제목: {p.title}", f"- 발생 사유: {p.reason}"]
    if p.has_product:
        lines += [f"- 상품: {p.product_name} (product_id {p.product_id}) · {p.amount:,}원 · {p.term_months}개월 · 적용금리 연 {p.applied_rate:.2f}% "
                  f"(기본 {p.base_rate:.2f}% + 우대 {p.bonus:.2f}%p) · 세후 이자 {p.after_tax_interest:,}원 ({p.calc_date} 기준)"]
    lines += ["- '이 상품', '이 제안', '해당 상품'은 위 제안을 뜻합니다. 필요한 수치는 get_current_proposal로 확인하세요.",
              "- 금액·기간을 바꾼 질문은 calculate_my_interest(product_id, amount, term_months)로 계산하고, 다른 기간 상품은 compare_deposit_products로 비교하세요.",
              "- 중도해지 질문은 get_current_proposal의 '중도해지 시 예시'와 get_product_info를 사용하세요.",
              f"- '지금보다 금리가 더 오르면 알려줘'는 create_rate_alert(product_id, term_months, threshold=현재 기본금리 + {config.BETTER_PRODUCT_MIN_IMPROVEMENT:.2f})로 저장하세요."]
    return "\n".join(lines)
