"""Personalised nudges: generation, compliance checks, staff approval, delivery and responses.

Workflow (human-in-the-loop):
    draft (검토 대기) --approve--> delivered (승인 · 고객 앱 표시)
                      --reject---> rejected (반려)
Only approved nudges appear in the customer app. Nothing is sent outside this prototype.
"""
from __future__ import annotations

import json
import re
from datetime import date

import numpy as np

from core import config, database
from core.utils import mask_name
from services import alerts, customer_analysis, simulation
from services.llm.base import LLMProvider
from services.llm.factory import generate_with_fallback
from services.recommendation import Recommendation, recommend_for_customer

TONES = {"info": "정보 제공형", "benefit": "혜택 강조형", "brief": "간결형"}
TRIGGER_TITLES = {"maturity": "만기 예정 예금, 이렇게 준비해 보세요", "matured": "만기된 예금 자금 안내",
                  "inflow_surge": "최근 들어온 목돈 관리 제안", "idle_funds": "여유자금 운용 제안"}
STATUS_LABELS = {"draft": "검토 대기", "delivered": "승인 · 고객 앱 표시", "rejected": "반려"}
RESPONSE_LABELS = {
    "viewed": "확인", "detail": "상품 자세히 보기", "interested": "관심 있음", "dismissed": "다음에 볼게요",
    "apply_intent": "가입 의향 표시 (실제 가입 아님)", "question": "추가 질문", "feedback_up": "도움 됨", "feedback_down": "도움 안 됨",
}
BANNED_PHRASES = ["무조건", "확정 수익", "수익 보장", "원금 보장", "100%", "손실 없는", "최고의 수익", "지금 안 하면", "놓치면 후회", "마감 임박"]
DECISION_PHRASES = ["직접 결정", "직접 선택", "고객님의 선택", "결정하시면", "선택하시면"]


# ------------------------------------------------------------------ message generation
def _facts(rec: Recommendation, cust: dict) -> dict:
    return {
        "고객명(마스킹)": mask_name(cust["name"]) + " 고객님",
        "추천 계기": rec.trigger_label(),
        "추천 상품": rec.product_name,
        "기간(개월)": rec.term_months,
        "예치 제안 금액(원)": rec.amount,
        "기본금리(%)": rec.base_rate,
        "우대금리(%p)": rec.bonus,
        "예상 적용금리(%)": rec.applied_rate,
        "세후 예상이자(원)": rec.after_tax_interest,
        "추천 이유": [r["text"] for r in rec.reasons],
    }


def template_message(rec: Recommendation, cust: dict, tone: str = "info") -> str:
    name = mask_name(cust["name"])
    if rec.trigger_type == "maturity":
        opener = "보유하신 정기예금의 만기가 다가오고 있어요."
    elif rec.trigger_type == "matured":
        opener = "만기된 정기예금 자금이 아직 재예치되지 않았어요."
    elif rec.trigger_type == "inflow_surge":
        opener = "최근 계좌에 목돈이 들어온 것으로 확인돼요."
    else:
        opener = "입출금 계좌에 당분간 쓰지 않을 여유자금이 있는 것으로 보여요."
    rate_line = f"{rec.product_name} {rec.term_months}개월 상품은 현재 예상 적용금리 연 {rec.applied_rate:.2f}%(기본 {rec.base_rate:.2f}% + 우대 {rec.bonus:.2f}%p)예요."
    interest_line = f"{rec.amount:,}원을 예치하면 만기 시 세후 약 {rec.after_tax_interest:,}원의 이자를 기대할 수 있어요."
    closing = "금리는 변동될 수 있으며, 가입 여부는 고객님께서 직접 결정하시면 됩니다."
    if tone == "brief":
        return f"{name} 고객님, {opener} {rate_line} {closing}"
    if tone == "benefit":
        bonus_txt = ", ".join(f"{b['name']}(+{b['bonus']:.2f}%p)" for b in rec.bonuses) or "기본금리"
        return (f"{name} 고객님, {opener}\n{rate_line}\n적용 가능한 우대조건: {bonus_txt}\n{interest_line}\n{closing}")
    return f"{name} 고객님, {opener}\n{rate_line}\n{interest_line}\n{closing}"


NUDGE_SYSTEM_PROMPT = """당신은 은행 직원의 넛지(맞춤 금융 안내) 메시지 초안 작성을 돕는 도우미입니다.
규칙:
- 제공된 사실(JSON)에 있는 숫자만 사용하고 새로운 수치를 만들지 마세요.
- 해요체 한국어, 3~5문장, 350자 이내.
- 과장·단정 표현 금지: 무조건, 확정 수익, 원금 보장, 100%, 지금 안 하면 등.
- 반드시 "금리는 변동될 수 있으며, 가입 여부는 고객님께서 직접 결정하시면 됩니다."라는 취지의 문장을 포함하세요.
- 고객 이름은 제공된 마스킹 이름만 사용하세요.
- 메시지 본문만 출력하세요."""


def generate_message(rec: Recommendation, cust: dict, tone: str, provider: LLMProvider):
    """Return (message, LLMResponse). Uses the LLM when available, else the template."""
    fallback = template_message(rec, cust, tone)
    prompt = (f"톤: {TONES.get(tone, tone)}\n사실 정보(JSON):\n"
              f"{json.dumps(_facts(rec, cust), ensure_ascii=False, indent=2)}\n\n위 정보로 고객 앱 알림 메시지 초안을 작성하세요.")
    resp = generate_with_fallback(provider, [{"role": "user", "content": prompt}], NUDGE_SYSTEM_PROMPT, fallback, max_tokens=800)
    return resp.text.strip(), resp


# ------------------------------------------------------------------ compliance
def compliance_check(message: str, rec: Recommendation, cust: dict) -> list[dict]:
    allowed_rates = {round(x, 2) for x in [rec.base_rate, rec.bonus, rec.applied_rate] + [b["bonus"] for b in rec.bonuses]}
    found_rates = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", message)]
    mismatched = [r for r in found_rates if round(r, 2) not in allowed_rates and r not in (15.4,)]
    banned = [w for w in BANNED_PHRASES if w in message]
    checks = [
        {"item": "마케팅(광고성) 정보 수신 동의", "passed": int(cust["marketing_consent"]) == 1,
         "detail": "동의" if int(cust["marketing_consent"]) == 1 else "미동의 고객 — 승인·표시 불가", "blocking": True},
        {"item": "금리 수치가 상품 데이터와 일치", "passed": not mismatched,
         "detail": "일치" if not mismatched else f"확인 필요: {mismatched}", "blocking": False},
        {"item": "과장·단정 표현 없음", "passed": not banned, "detail": "없음" if not banned else f"발견: {banned}", "blocking": False},
        {"item": "고객 결정권 안내 문구 포함", "passed": any(p in message for p in DECISION_PHRASES),
         "detail": "포함" if any(p in message for p in DECISION_PHRASES) else "누락", "blocking": False},
        {"item": "금리 변동 가능성 고지", "passed": "변동" in message, "detail": "포함" if "변동" in message else "누락", "blocking": False},
        {"item": "메시지 길이 400자 이내", "passed": len(message) <= 400, "detail": f"{len(message)}자", "blocking": False},
    ]
    return checks


def can_approve(checks: list[dict]) -> bool:
    return all(c["passed"] for c in checks if c["blocking"])


# ------------------------------------------------------------------ persistence
def create_nudge(rec: Recommendation, message: str, tone: str, generator: str, is_llm: bool, created_by: str,
                 campaign_id: int | None = None, score: float | None = None, score_method: str = "") -> int:
    cust = customer_analysis.get_customer(rec.customer_id)
    checks = compliance_check(message, rec, cust)
    nudge_id = database.execute(
        "INSERT INTO nudges (customer_id, campaign_id, product_id, term_months, amount, applied_rate, trigger_type, trigger_key, "
        "reasons_json, message, tone, generator, is_llm, compliance_json, status, created_by, created_at, created_sim_date, score, score_method) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (rec.customer_id, campaign_id, rec.product_id, rec.term_months, rec.amount, rec.applied_rate, rec.trigger_type,
         rec.trigger_key, json.dumps({"reasons": rec.reasons, "bonuses": rec.bonuses, "base_rate": rec.base_rate,
                                      "bonus": rec.bonus, "after_tax_interest": rec.after_tax_interest,
                                      "product_name": rec.product_name, "alternatives": rec.alternatives,
                                      "notes": rec.notes, "pre_tax_interest": rec.pre_tax_interest, "tax": rec.tax,
                                      "planned_reserve": rec.planned_reserve}, ensure_ascii=False),
         message, tone, generator, int(is_llm), json.dumps(checks, ensure_ascii=False), "draft", created_by,
         database.now_str(), simulation.sim_date().isoformat(), score, score_method),
    )
    database.log_event(created_by, "넛지 초안 생성", f"nudge:{nudge_id}", {"customer": rec.customer_id, "generator": generator})
    return nudge_id


def get_nudge(nudge_id: int) -> dict | None:
    n = database.query_one("SELECT * FROM nudges WHERE nudge_id=?", (nudge_id,))
    if n:
        n["reasons"] = json.loads(n["reasons_json"] or "{}")
        n["checks"] = json.loads(n["compliance_json"] or "[]")
    return n


def list_nudges(status: str | None = None, customer_id: str | None = None) -> list[dict]:
    sql, params = "SELECT n.*, c.name AS customer_name, c.marketing_consent FROM nudges n JOIN customers c USING(customer_id) WHERE 1=1", []
    if status:
        sql += " AND n.status=?"
        params.append(status)
    if customer_id:
        sql += " AND n.customer_id=?"
        params.append(customer_id)
    sql += " ORDER BY n.nudge_id DESC"
    rows = database.query_all(sql, params)
    for n in rows:
        n["reasons"] = json.loads(n["reasons_json"] or "{}")
        n["checks"] = json.loads(n["compliance_json"] or "[]")
    return rows


def _rec_from_nudge(n: dict) -> Recommendation:
    r = n["reasons"]
    return Recommendation(customer_id=n["customer_id"], available=True, trigger_type=n["trigger_type"], product_id=n["product_id"],
                          product_name=r.get("product_name", ""), term_months=n["term_months"], amount=n["amount"],
                          base_rate=r.get("base_rate", 0), bonus=r.get("bonus", 0), applied_rate=n["applied_rate"],
                          after_tax_interest=r.get("after_tax_interest", 0), bonuses=r.get("bonuses", []), reasons=r.get("reasons", []))


def approve_nudge(nudge_id: int, reviewer: str, note: str = "", edited_message: str | None = None) -> tuple[bool, str]:
    n = get_nudge(nudge_id)
    if not n or n["status"] != "draft":
        return False, "검토 대기 상태의 넛지만 승인할 수 있습니다."
    message = (edited_message or n["message"]).strip()
    cust = customer_analysis.get_customer(n["customer_id"])
    checks = compliance_check(message, _rec_from_nudge(n), cust)
    if not can_approve(checks):
        database.execute("UPDATE nudges SET compliance_json=? WHERE nudge_id=?", (json.dumps(checks, ensure_ascii=False), nudge_id))
        return False, "필수 점검 항목(마케팅 수신 동의)을 충족하지 않아 승인할 수 없습니다."
    if n["customer_id"] in _opted_out():
        return False, "고객이 맞춤 제안 수신을 해제해 승인할 수 없습니다."
    sim_d = simulation.sim_date().isoformat()
    now = database.now_str()
    database.execute(
        "UPDATE nudges SET message=?, compliance_json=?, status='delivered', reviewer=?, review_note=?, reviewed_at=?, "
        "delivered_at=?, delivered_sim_date=? WHERE nudge_id=?",
        (message, json.dumps(checks, ensure_ascii=False), reviewer, note, now, now, sim_d, nudge_id),
    )
    title = TRIGGER_TITLES.get(n["trigger_type"], "맞춤 금융 제안")
    # delivered only to this customer's inbox; the dedupe key prevents a second delivery of the same nudge
    alerts.notify(n["customer_id"], "nudge", title, message, nudge_id, n["product_id"], f"nudge:{nudge_id}",
                  n["generator"], "bank_nudge", sim_d)
    database.log_event(reviewer, "넛지 승인", f"nudge:{nudge_id}", note)
    return True, "승인되었습니다. 고객용 AI 비서 메인 화면(오늘의 맞춤 금융 제안)과 알림함에 표시됩니다."


def reject_nudge(nudge_id: int, reviewer: str, note: str = "") -> None:
    database.execute(
        "UPDATE nudges SET status='rejected', reviewer=?, review_note=?, reviewed_at=? WHERE nudge_id=? AND status='draft'",
        (reviewer, note, database.now_str(), nudge_id),
    )
    database.log_event(reviewer, "넛지 반려", f"nudge:{nudge_id}", note)


def record_response(nudge_id: int, customer_id: str, action: str, detail: str = "") -> None:
    database.execute(
        "INSERT INTO nudge_responses (nudge_id, customer_id, action, detail, created_at, sim_date) VALUES (?,?,?,?,?,?)",
        (nudge_id, customer_id, action, detail, database.now_str(), simulation.sim_date().isoformat()),
    )


def responses(nudge_id: int | None = None) -> list[dict]:
    if nudge_id:
        return database.query_all("SELECT * FROM nudge_responses WHERE nudge_id=? ORDER BY response_id", (nudge_id,))
    return database.query_all("SELECT * FROM nudge_responses ORDER BY response_id DESC")


def _already_exists(customer_id: str, trigger_key: str) -> bool:
    return database.scalar("SELECT COUNT(*) FROM nudges WHERE customer_id=? AND trigger_key=?", (customer_id, trigger_key)) > 0


# ------------------------------------------------------------------ auto engine & campaigns
def _opted_out() -> set[str]:
    return {r["customer_id"] for r in database.query_all("SELECT customer_id FROM customer_preferences WHERE nudge_opt_out=1")}


def scan_opportunities(step: int) -> list[dict]:
    """Proactive engine run at each simulated week (financial-situation based proposals).

    Creates DRAFT nudges only — never delivered automatically; staff must review and approve them.
      1) time deposit matures within MATURITY_WINDOW_DAYS
      2) long-term idle funds >= IDLE_NUDGE_MIN kept for >= IDLE_PERSIST_MONTHS months
         (at most AUTO_IDLE_DRAFTS_PER_WEEK new drafts per week, highest interest score first)
    Customers without marketing consent, who opted out of bank proposals, or who have no eligible product
    are skipped; skipped customers are reported as 'auto_skip' events (not drafted).
    """
    from services import scoring  # local import keeps the import graph acyclic

    events = []
    today = simulation.sim_date(step)
    opted_out = _opted_out()
    rows = database.query_all(
        "SELECT a.account_id, a.customer_id, a.maturity_date, c.marketing_consent FROM accounts a JOIN customers c USING(customer_id) "
        "WHERE a.account_type='정기예금'"
    )
    for r in rows:
        days = (date.fromisoformat(r["maturity_date"]) - today).days
        key = f"maturity:{r['account_id']}"
        if not (0 <= days <= config.MATURITY_WINDOW_DAYS) or _already_exists(r["customer_id"], key):
            continue
        if not int(r["marketing_consent"]) or r["customer_id"] in opted_out:
            if not _skip_logged(r["customer_id"], key):
                _log_skip(r["customer_id"], key, "마케팅 수신 미동의" if not int(r["marketing_consent"]) else "고객이 맞춤 제안 해제")
                events.append({"type": "auto_skip", "customer_id": r["customer_id"], "reason": "consent/opt-out",
                               "sim_date": today.isoformat()})
            continue
        rec = recommend_for_customer(r["customer_id"], step)
        if not rec.available or rec.trigger_key != key:
            continue
        cust = customer_analysis.get_customer(r["customer_id"])
        nid = create_nudge(rec, template_message(rec, cust, "info"), "info", "규칙 기반 템플릿 (자동 탐지)", False, "자동 탐지 엔진")
        events.append({"type": "auto_nudge_draft", "trigger": "maturity", "customer_id": r["customer_id"], "nudge_id": nid,
                       "days_to_maturity": days, "sim_date": today.isoformat()})

    # long-term idle funds (weekly cap, highest score first)
    tt = scoring.target_table(today)
    cand = tt[(tt["idle_funds"] >= config.IDLE_NUDGE_MIN) & tt["long_term_idle"] & tt["nudge_allowed"]]
    created = 0
    for _, c in cand.sort_values("score", ascending=False).iterrows():
        if created >= config.AUTO_IDLE_DRAFTS_PER_WEEK:
            break
        cid = c["customer_id"]
        if database.scalar("SELECT COUNT(*) FROM nudges WHERE customer_id=? AND status IN ('draft','delivered')", (cid,)) > 0:
            continue  # one open proposal per customer at a time
        rec = recommend_for_customer(cid, step)
        if not rec.available or rec.trigger_type != "idle_funds" or _already_exists(cid, rec.trigger_key):
            continue
        cust = customer_analysis.get_customer(cid)
        nid = create_nudge(rec, template_message(rec, cust, "info"), "info", "규칙 기반 템플릿 (자동 탐지)", False, "자동 탐지 엔진",
                           score=float(c["score"]), score_method="rule_based_v2")
        created += 1
        events.append({"type": "auto_nudge_draft", "trigger": "idle_funds", "customer_id": cid, "nudge_id": nid,
                       "sim_date": today.isoformat()})
    return events


def _skip_logged(customer_id: str, key: str) -> bool:
    return database.scalar("SELECT COUNT(*) FROM audit_log WHERE action='자동 탐지 제외' AND target=?", (f"{customer_id}:{key}",)) > 0


def _log_skip(customer_id: str, key: str, reason: str) -> None:
    database.log_event("자동 탐지 엔진", "자동 탐지 제외", f"{customer_id}:{key}", reason)


def create_campaign(name: str, customer_ids: list[str], holdout_ratio: float, seed: int, criteria: dict,
                    created_by: str, scores: dict[str, float] | None = None, score_method: str = "") -> dict:
    """Randomly split selected customers into treatment / control (hold-out) groups.

    Treatment customers get a DRAFT nudge (template). Control customers get no nudge; their assignment is
    stored so that responses can later be compared (Phase 3 A/B analysis). No results are simulated.
    """
    scores = scores or {}
    rng = np.random.default_rng(seed)
    ids = list(customer_ids)
    n_control = int(round(len(ids) * holdout_ratio))
    control = set(rng.choice(ids, size=n_control, replace=False).tolist()) if n_control else set()
    cid = database.execute(
        "INSERT INTO campaigns (name, objective, criteria_json, holdout_ratio, random_seed, score_method, created_at, created_sim_date, created_by) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        (name, "정기예금 가입 유도", json.dumps(criteria, ensure_ascii=False), holdout_ratio, seed, score_method,
         database.now_str(), simulation.sim_date().isoformat(), created_by),
    )
    created, skipped = 0, []
    opted_out = _opted_out()
    for c in ids:
        group = "control" if c in control else "treatment"
        nudge_id = None
        if group == "treatment":
            rec = recommend_for_customer(c)
            cust = customer_analysis.get_customer(c)
            if rec.available and int(cust["marketing_consent"]) == 1 and c not in opted_out:
                nudge_id = create_nudge(rec, template_message(rec, cust, "info"), "info", "규칙 기반 템플릿 (캠페인)", False,
                                        created_by, campaign_id=cid, score=scores.get(c), score_method=score_method)
                created += 1
            else:
                skipped.append(c)
        database.execute(
            "INSERT INTO campaign_assignments (campaign_id, customer_id, group_label, nudge_id, score) VALUES (?,?,?,?,?)",
            (cid, c, group, nudge_id, scores.get(c)),
        )
    database.log_event(created_by, "캠페인 생성", f"campaign:{cid}", {"n": len(ids), "control": n_control, "drafts": created})
    return {"campaign_id": cid, "n_total": len(ids), "n_control": n_control, "n_treatment": len(ids) - n_control,
            "drafts_created": created, "skipped": skipped}


def pending_count() -> int:
    return int(database.scalar("SELECT COUNT(*) FROM nudges WHERE status='draft'"))

