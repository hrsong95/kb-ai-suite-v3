"""Tool registry shared by the staff and customer AI.

Every fact (balances, rates, interest, eligibility, recommendations) comes from these deterministic Python
functions. A real LLM only decides WHICH tool to call and explains the result; in demo mode the rule-based
routers call the same tools. Tools that change data (alert registration, preference update, nudge draft)
validate their input here, never in the LLM.

Security: customer tools are bound to the logged-in (demo) customer through ToolContext.customer_id and do not
accept a customer id as input, so the customer AI can only read that customer's own data.
"""
from __future__ import annotations

import calendar
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable

import numpy as np
import pandas as pd

from core import config, database
from core.utils import fmt_krw_short
from services import alerts, customer_analysis, nudges, preferences, products, proposals, responses, scoring, simulation
from services.recommendation import Recommendation, early_termination_example, early_termination_rate, recommend_for_customer


@dataclass
class ToolContext:
    audience: str                       # "staff" | "customer"
    customer_id: str | None = None      # customer app: the logged-in demo customer (fixed)
    actor: str = "직원"
    provider: Any = None                # LLM provider (used by draft_nudge for message wording)
    memory: dict = field(default_factory=dict)     # staff: last customer discussed
    trace: list = field(default_factory=list)      # [{"tool", "label", "input", "ok", "summary"}]
    actions: list = field(default_factory=list)    # UI hints, e.g. {"label":..., "watch": pid} / {"label":..., "tab":...}
    request_text: str = ""
    proposal: Any = None                # customer app: the main-screen proposal being discussed (services.proposals.Proposal)


@dataclass
class Tool:
    name: str
    label: str                          # Korean label shown in the tool trace
    description: str
    parameters: dict
    handler: Callable[[ToolContext, dict], dict]
    audience: tuple = ("staff", "customer")


class ToolError(Exception):
    """Expected, user-facing error (bad input, not allowed). Returned to the LLM as is_error."""


# ------------------------------------------------------------------ helpers
def _conv(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (date, pd.Timestamp)):
        return o.isoformat()[:10]
    return str(o)


def clean(obj):
    """JSON-safe copy (numpy / NaN / dates)."""
    def fix(x):
        if isinstance(x, float) and x != x:
            return None
        if isinstance(x, dict):
            return {str(k): fix(v) for k, v in x.items()}
        if isinstance(x, list):
            return [fix(v) for v in x]
        return x
    return fix(json.loads(json.dumps(obj, ensure_ascii=False, default=_conv)))


def _today() -> date:
    return simulation.sim_date()


def _add_action(ctx: ToolContext, action: dict) -> None:
    if all(a.get("label") != action.get("label") for a in ctx.actions):
        ctx.actions.append(action)


def _term(value, default: int = 12) -> int:
    try:
        t = int(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        raise ToolError("기간(개월)은 숫자로 입력해 주세요.")
    if t not in config.DEPOSIT_TERMS:
        raise ToolError(f"정기예금 기간은 {', '.join(map(str, config.DEPOSIT_TERMS))}개월 중에서 선택할 수 있습니다.")
    return t


def _amount(value) -> int | None:
    if value in (None, ""):
        return None
    try:
        a = int(float(value))
    except (TypeError, ValueError):
        raise ToolError("금액은 원 단위 숫자로 입력해 주세요.")
    if a <= 0 or a > 10_000_000_000:
        raise ToolError("금액은 1원 이상 100억 원 이하로 입력해 주세요.")
    return a


def resolve_customer(ctx: ToolContext, args: dict) -> str:
    """Customer app: always the bound customer. Staff: customer_id, name, or the last customer discussed."""
    if ctx.audience == "customer":
        return ctx.customer_id
    cid = (args.get("customer_id") or "").strip().upper()
    name = (args.get("name") or args.get("customer_name") or "").strip()
    if cid:
        if not customer_analysis.get_customer(cid):
            raise ToolError(f"고객번호 {cid}를 찾을 수 없습니다.")
    elif name:
        rows = database.query_all("SELECT customer_id, name, age FROM customers WHERE name=?", (name,)) or \
            database.query_all("SELECT customer_id, name, age FROM customers WHERE name LIKE ?", (f"%{name}%",))
        if not rows:
            raise ToolError(f"'{name}' 고객을 찾을 수 없습니다.")
        if len(rows) > 1:
            cands = ", ".join(f"{r['name']}({r['customer_id']}, {r['age']}세)" for r in rows[:6])
            raise ToolError(f"'{name}' 이름의 고객이 {len(rows)}명입니다. 고객번호로 지정해 주세요: {cands}")
        cid = rows[0]["customer_id"]
    else:
        cid = ctx.memory.get("last_customer_id")
        if not cid:
            raise ToolError("대상 고객이 지정되지 않았습니다. 고객 이름이나 고객번호를 알려 주세요.")
    ctx.memory["last_customer_id"] = cid
    ctx.memory["last_customer_name"] = customer_analysis.get_customer(cid)["name"]
    return cid


def rec_to_dict(rec: Recommendation, include_early: bool = True) -> dict:
    if not rec.available:
        return {"추천 가능": False, "사유": rec.blocked_reasons}
    d = {
        "추천 가능": True, "추천 계기": rec.trigger_label(), "상품ID": rec.product_id, "상품명": rec.product_name,
        "기간(개월)": rec.term_months, "예치 제안 금액(원)": rec.amount, "기본금리(%)": rec.base_rate, "우대금리(%p)": rec.bonus,
        "예상 적용금리(%)": rec.applied_rate, "세전 이자(원)": rec.pre_tax_interest, "이자소득세(원)": rec.tax,
        "세후 이자(원)": rec.after_tax_interest, "적용 우대조건": [f"{b['name']} +{b['bonus']:.2f}%p ({b['why']})" for b in rec.bonuses],
        "추천 이유": [r["text"] for r in rec.reasons], "유의사항": rec.notes, "대안 상품": rec.alternatives,
        "예정 지출로 제외한 금액(원)": rec.planned_reserve, "기준 금리 시점": f"시뮬레이션 {simulation.get_sim_state()['step']}주차",
    }
    if include_early:
        d["중도해지 시 예시"] = early_termination_example(rec.amount, rec.base_rate, rec.term_months)
    return d


def _customer_basic(cust: dict) -> dict:
    return {"고객번호": cust["customer_id"], "이름": cust["name"], "나이": int(cust["age"]), "직업": cust["occupation"],
            "등급": cust["segment"], "투자성향": cust["risk_profile"], "마케팅 수신 동의": bool(int(cust["marketing_consent"])),
            "주 이용 채널": cust["preferred_channel"], "기본정보상 선호 기간(개월)": int(cust["preferred_term"])}


def _summary(fs: dict) -> dict:
    return {
        "입출금 잔액(원)": fs["demand_balance"], "정기예금 잔액(원)": fs["deposit_balance"], "적금 잔액(원)": fs["savings_balance"],
        "대출 잔액(원)": fs["loan_balance"], "만기 후 미재예치(원)": fs["matured_unclaimed"],
        "월평균 입금(원)": round(fs["avg_inflow"]), "월평균 지출(원)": round(fs["avg_outflow"]),
        "비상자금 기준(원)": round(fs["emergency_reserve"]), "여유자금 추정(원)": round(fs["idle_funds"]),
        "여유자금 연속 유지(개월)": fs["idle_months"], "장기 유휴자금 여부": fs["long_term_idle"],
        "월 저축률(%)": round(fs["savings_rate"] * 100, 1), "최근 입금 증가 배수": round(fs["inflow_surge_ratio"], 2),
        "여유자금 계산 방식": f"입출금 잔액 − 월평균 지출 × {config.EMERGENCY_RESERVE_MONTHS}개월 (연구용 가정)",
    }


def _deposits(fs: dict) -> list[dict]:
    rows = [{"상품명": d["product_name"], "잔액(원)": int(d["balance"]), "약정금리(%)": d["interest_rate"], "기간(개월)": d["term_months"],
             "만기일": d["maturity_date"], "만기까지(일)": d["days_to_maturity"], "상태": "보유 중"} for d in fs["maturing_deposits"]]
    rows += [{"상품명": d["product_name"], "잔액(원)": int(d["balance"]), "약정금리(%)": d["interest_rate"], "기간(개월)": d["term_months"],
              "만기일": d["maturity_date"], "만기까지(일)": d["days_to_maturity"], "상태": "만기 후 미재예치"} for d in fs["matured_deposits"]]
    return rows


def _month_range(which: str, today: date) -> tuple[date, date]:
    y, m = today.year, today.month
    if which == "next_month":
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])


# ------------------------------------------------------------------ staff tools
def t_find_targets(ctx: ToolContext, a: dict) -> dict:
    df = scoring.target_table(_today())
    trig = a.get("trigger") or "any"
    if trig == "idle":
        df = df[df["idle_funds"] >= config.MIN_IDLE_FUNDS_FOR_OFFER]
    elif trig == "maturity":
        df = df[(df["days_to_next_maturity"].fillna(999) <= config.MATURITY_WINDOW_DAYS) | (df["matured_unclaimed"] > 0)]
    elif trig == "surge":
        df = df[df["inflow_surge_ratio"] >= config.INFLOW_SURGE_RATIO]
    df = df[df["has_trigger"]]
    blocked = df[~df["nudge_allowed"]]["block_reason"].value_counts().to_dict()
    show = df if a.get("include_blocked") else df[df["nudge_allowed"]]
    limit = max(1, min(int(a.get("limit") or 10), 30))
    show = show.sort_values("score", ascending=False).head(limit)
    rows = [{"고객번호": r["customer_id"], "이름": r["name"], "나이": int(r["age"]), "관심도 점수": float(r["score"]),
             "여유자금(원)": round(r["idle_funds"]), "유지(개월)": int(r["idle_months"]),
             "다음 만기(일)": None if r["days_to_next_maturity"] != r["days_to_next_maturity"] else int(r["days_to_next_maturity"]),
             "신호": r["signals"], "넛지 가능": bool(r["nudge_allowed"]), "제한 사유": r["block_reason"] or "-"} for _, r in show.iterrows()]
    return {"기준일": _today().isoformat(), "조건": trig, "신호 보유 고객 수": int(len(df)),
            "넛지 가능 고객 수": int(df["nudge_allowed"].sum()), "제한 사유별 고객 수": blocked, "상위 고객": rows,
            "점수 설명": "관심도 점수(0~100)는 규칙 기반 우선순위 점수이며 가입확률이 아니고 넛지 효과(인과효과)도 아닙니다."}


def t_search_customers(ctx: ToolContext, a: dict) -> dict:
    today = _today()
    df = scoring.target_table(today)
    conds = []
    if a.get("min_idle_funds") not in (None, ""):
        v = _amount(a["min_idle_funds"])
        df = df[df["idle_funds"] >= v]
        conds.append(f"여유자금 {fmt_krw_short(v)} 이상")
    if a.get("min_idle_months"):
        df = df[df["idle_months"] >= int(a["min_idle_months"])]
        conds.append(f"여유자금 {int(a['min_idle_months'])}개월 이상 유지")
    acc = database.query_df("SELECT customer_id, product_name, balance, maturity_date FROM accounts WHERE account_type='정기예금'")
    acc["maturity"] = pd.to_datetime(acc["maturity_date"]).dt.date
    if a.get("maturity_month") in ("this_month", "next_month"):
        start, end = _month_range(a["maturity_month"], today)
        start = max(start, today)
        hit = acc[(acc["maturity"] >= start) & (acc["maturity"] <= end)]
        df = df[df["customer_id"].isin(hit["customer_id"])]
        conds.append(f"정기예금 만기 {start.isoformat()}~{end.isoformat()}")
    elif a.get("maturity_within_days"):
        n = int(a["maturity_within_days"])
        hit = acc[(acc["maturity"] >= today) & (acc["maturity"] <= today + timedelta(days=n))]
        df = df[df["customer_id"].isin(hit["customer_id"])]
        conds.append(f"정기예금 만기 {n}일 이내")
    else:
        hit = acc[acc["maturity"] >= today]
    if a.get("marketing_consent") is not None:
        df = df[df["marketing_consent"] == int(bool(a["marketing_consent"]))]
        conds.append("마케팅 수신 동의" if a["marketing_consent"] else "마케팅 수신 미동의")
    if a.get("name"):
        df = df[df["name"].str.contains(str(a["name"]))]
        conds.append(f"이름에 '{a['name']}' 포함")
    if a.get("segment"):
        df = df[df["segment"] == a["segment"]]
        conds.append(f"등급 {a['segment']}")
    nxt = hit.sort_values("maturity").groupby("customer_id").first()
    sort = a.get("sort_by") or ("maturity" if a.get("maturity_month") or a.get("maturity_within_days") else "idle_funds")
    df = df.assign(_mat=df["customer_id"].map(nxt["maturity"]) if not nxt.empty else None)
    df = df.sort_values("_mat" if sort == "maturity" else ("score" if sort == "score" else "idle_funds"),
                        ascending=sort == "maturity", na_position="last")
    limit = max(1, min(int(a.get("limit") or 20), 50))
    rows = []
    for _, r in df.head(limit).iterrows():
        m = nxt.loc[r["customer_id"]] if r["customer_id"] in nxt.index else None
        rows.append({"고객번호": r["customer_id"], "이름": r["name"], "나이": int(r["age"]), "등급": r["segment"],
                     "여유자금(원)": round(r["idle_funds"]), "유지(개월)": int(r["idle_months"]),
                     "만기 예금": f"{m['maturity'].isoformat()} · {int(m['balance']):,}원" if m is not None else "-",
                     "마케팅 동의": bool(r["marketing_consent"]), "관심도 점수": float(r["score"]),
                     "넛지 가능": bool(r["nudge_allowed"]), "제한 사유": r["block_reason"] or "-"})
    return {"기준일": today.isoformat(), "조건": conds or ["조건 없음"], "해당 고객 수": int(len(df)), "고객 목록": rows}


def t_customer_profile(ctx: ToolContext, a: dict) -> dict:
    cid = resolve_customer(ctx, a)
    cust = customer_analysis.get_customer(cid)
    fs = customer_analysis.financial_summary(cid, _today())
    tt = scoring.target_table(_today())
    row = tt[tt["customer_id"] == cid].iloc[0]
    prefs = preferences.get(cid)
    out = {
        "기본정보": _customer_basic(cust), "금융 요약": _summary(fs), "정기예금": _deposits(fs),
        "월별 입출금(최근 6개월)": customer_analysis.get_cashflows(cid)[["month", "inflow", "outflow", "end_balance"]].to_dict("records"),
        "금융 니즈": customer_analysis.financial_needs(cid, _today()),
        "고객 설정": {"선호 기간(개월)": prefs["preferred_term"], "출처": prefs["preferred_term_source"],
                  "예정 지출": preferences.describe(prefs), "맞춤 제안 수신 해제": prefs["nudge_opt_out"]},
        "고객이 요청한 알림": [alerts.describe_rule(r) for r in alerts.list_rules(cid, "active")],
        "관심상품": products.watchlist(cid),
        "관심도 점수(규칙 기반, 확률 아님)": float(row["score"]),
        "점수 구성": {scoring.COMPONENT_LABELS[k]: float(row[k]) for k in scoring.COMPONENT_LABELS},
        "넛지 가능 여부": bool(row["nudge_allowed"]), "제한 사유": row["block_reason"] or "-",
        "넛지 현황": {"검토 대기": len(nudges.list_nudges("draft", cid)), "고객 앱 표시": len(nudges.list_nudges("delivered", cid))},
        "기준일": _today().isoformat(),
    }
    return out


def t_recommend(ctx: ToolContext, a: dict) -> dict:
    cid = resolve_customer(ctx, a)
    term = _term(a["term_months"]) if a.get("term_months") else None
    rec = recommend_for_customer(cid, term_override=term, amount_override=_amount(a.get("amount")))
    out = rec_to_dict(rec)
    out["고객"] = customer_analysis.get_customer(cid)["name"]
    if rec.available:
        _add_action(ctx, {"label": f"관심상품 등록: {rec.product_name}", "watch": rec.product_id})
        _add_action(ctx, {"label": "정기예금 상품 비교", "tab": "상품"})
    return out


def t_compare(ctx: ToolContext, a: dict) -> dict:
    term = _term(a.get("term_months"), preferences.get(ctx.customer_id)["preferred_term"] if ctx.audience == "customer" else 12)
    has_customer = ctx.audience == "customer" or a.get("customer_id") or a.get("name")
    if has_customer:
        cid = resolve_customer(ctx, a)
        cust = customer_analysis.get_customer(cid)
        fs = customer_analysis.financial_summary(cid, _today())
        amount = _amount(a.get("amount")) or customer_analysis.reference_amount(fs, 10_000_000)
        cmp = products.compare_for_customer(cust, amount, term, {"has_deposit_history": fs["has_deposit_history"]})
        rows = cmp[["product_id", "상품명", "기본금리(%)", "적용 가능 우대(%p)", "예상 적용금리(%)", "세후 예상이자(원)", "가입 가능", "비고"]]
        if ctx.audience == "customer":
            _add_action(ctx, {"label": "상품 상세 비교", "tab": "상품"})
        return {"고객": cust["name"], "기간(개월)": term, "기준 금액(원)": amount, "기준": f"시뮬레이션 {simulation.get_sim_state()['step']}주차 금리",
                "비교": rows.to_dict("records"), "설명": "예상 적용금리 = 기본금리 + 고객이 현재 충족 가능한 우대금리. 세후 = 이자소득세 15.4% 차감, 단리."}
    df = products.search_products(term_months=term)
    return {"기간(개월)": term, "기준": f"시뮬레이션 {simulation.get_sim_state()['step']}주차 금리",
            "비교": df[["product_id", "product_name", "base_rate", "max_rate", "join_member", "min_amount"]].to_dict("records")}


def t_calc_interest(ctx: ToolContext, a: dict) -> dict:
    amount = _amount(a.get("amount"))
    if not amount:
        raise ToolError("예치 금액이 필요합니다.")
    term = _term(a.get("term_months"))
    rate = a.get("rate")
    source = "입력 금리"
    if rate in (None, ""):
        pid = a.get("product_id")
        if not pid:
            raise ToolError("금리를 알 수 없습니다. 상품(product_id)을 지정하거나 금리를 알려 주세요. 금리를 임의로 가정하지 마세요.")
        rate = simulation.product_rate(pid, term)
        if rate is None:
            raise ToolError(f"{pid} 상품에는 {term}개월 금리가 없습니다.")
        source = f"{products.get_product(pid)['product_name']} 기본금리 (시뮬레이션 {simulation.get_sim_state()['step']}주차)"
    rate = float(rate)
    if not (0 < rate <= 20):
        raise ToolError("금리는 0~20% 사이로 입력해 주세요.")
    method = a.get("method") or "simple"
    r = products.calc_interest(amount, rate, term, "monthly_compound" if method == "monthly_compound" else "simple")
    return {"예치금액(원)": amount, "기간(개월)": term, "연 금리(%)": rate, "금리 출처": source,
            "계산 방식": "월복리" if r["method"] == "monthly_compound" else "단리", "세전 이자(원)": r["pre_tax_interest"],
            "이자소득세 15.4%(원)": r["tax"], "세후 이자(원)": r["after_tax_interest"], "만기 수령액(원)": r["maturity_amount"]}


def t_draft_nudge(ctx: ToolContext, a: dict) -> dict:
    cid = resolve_customer(ctx, a)
    cust = customer_analysis.get_customer(cid)
    if int(cust["marketing_consent"]) != 1:
        raise ToolError(f"{cust['name']} 고객은 마케팅(광고성) 정보 수신에 동의하지 않아 넛지 초안을 만들 수 없습니다.")
    if preferences.get(cid)["nudge_opt_out"]:
        raise ToolError(f"{cust['name']} 고객이 맞춤 제안 수신을 해제해 넛지 초안을 만들 수 없습니다.")
    existing = nudges.list_nudges("draft", cid)
    if existing:
        n = existing[0]
        return {"결과": "이미 검토 대기 중인 초안이 있어 새로 만들지 않았습니다.", "nudge_id": n["nudge_id"], "고객": cust["name"],
                "상태": "검토 대기 (직원 승인 전 고객에게 표시되지 않음)", "메시지": n["message"]}
    term = _term(a["term_months"]) if a.get("term_months") else None
    rec = recommend_for_customer(cid, term_override=term, amount_override=_amount(a.get("amount")))
    if not rec.available:
        raise ToolError("추천 가능한 상품이 없어 초안을 만들 수 없습니다: " + " / ".join(rec.blocked_reasons))
    tone = a.get("tone") if a.get("tone") in nudges.TONES else "info"
    if ctx.provider is not None and getattr(ctx.provider, "is_live", False):
        msg, resp = nudges.generate_message(rec, cust, tone, ctx.provider)
        gen, is_llm = (resp.source_label if not resp.is_demo else "규칙 기반 템플릿"), not resp.is_demo
    else:
        msg, gen, is_llm = nudges.template_message(rec, cust, tone), "규칙 기반 템플릿", False
    nid = nudges.create_nudge(rec, msg, tone, gen, is_llm, ctx.actor)
    checks = nudges.compliance_check(msg, rec, cust)
    return {"결과": "넛지 초안을 저장했습니다. '넛지 검토·승인' 메뉴에서 직원이 승인해야 고객 앱에 표시됩니다.", "nudge_id": nid,
            "고객": cust["name"], "상품": rec.product_name, "기간(개월)": rec.term_months, "금액(원)": rec.amount,
            "예상 적용금리(%)": rec.applied_rate, "넛지 계기": rec.trigger_label(), "메시지": msg, "작성": gen,
            "점검 결과": [f"{'통과' if c['passed'] else '확인 필요'} · {c['item']} ({c['detail']})" for c in checks],
            "상태": "검토 대기 (외부 발송 없음)"}


def t_pending_nudges(ctx: ToolContext, a: dict) -> dict:
    cid = resolve_customer(ctx, a) if (a.get("customer_id") or a.get("name")) else None
    rows = nudges.list_nudges("draft", cid)
    return {"검토 대기 건수": len(rows), "목록": [
        {"nudge_id": n["nudge_id"], "고객번호": n["customer_id"], "고객": customer_analysis.get_customer(n["customer_id"])["name"],
         "계기": n["trigger_type"], "상품": n["product_id"], "금액(원)": n["amount"], "생성일(가상)": n["created_sim_date"]} for n in rows[:20]]}


def t_search_products(ctx: ToolContext, a: dict) -> dict:
    term = _term(a["term_months"]) if a.get("term_months") else None
    df = products.search_products(a.get("keyword") or "", term, float(a.get("min_rate") or 0))
    cols = ["product_id", "product_name", "term_months", "base_rate", "max_rate", "join_member", "min_amount"]
    return {"기준": f"시뮬레이션 {simulation.get_sim_state()['step']}주차 금리 (가상 상품)", "검색 결과": df[cols].head(30).to_dict("records")}


def t_product_info(ctx: ToolContext, a: dict) -> dict:
    pid = (a.get("product_id") or "").strip()
    if not pid and a.get("product_name"):
        hit = products.list_products()
        hit = hit[hit["product_name"].str.replace("(가상)", "").str.contains(str(a["product_name"]).replace("(가상)", "").strip())]
        pid = hit.iloc[0]["product_id"] if not hit.empty else ""
    p = products.get_product(pid) if pid else None
    if not p:
        names = ", ".join(f"{r['product_id']} {r['product_name']}" for _, r in products.list_products().iterrows())
        raise ToolError(f"상품을 찾을 수 없습니다. 가능한 상품: {names}")
    rates = simulation.rates_at()
    rates = rates[rates["product_id"] == pid][["term_months", "base_rate", "max_rate"]].to_dict("records")
    base12 = next((r["base_rate"] for r in rates if r["term_months"] == 12), rates[0]["base_rate"] if rates else 0)
    et = [{"경과 기간": f"{m}개월", "중도해지 이율(%)": early_termination_rate(base12, m)} for m in (0.5, 1, 3, 6, 9)]
    et[0]["경과 기간"] = "1개월 미만"
    if ctx.audience == "customer":
        _add_action(ctx, {"label": f"관심상품 등록: {p['product_name']}", "watch": pid})
    return {"상품ID": pid, "상품명": p["product_name"], "설명": p["description"], "가입 대상": p["join_member"], "가입 방법": p["join_way"],
            "최소 가입금액(원)": p["min_amount"], "최대 가입금액(원)": p["max_amount"],
            "우대조건": [f"{c['name']} +{c['bonus']:.2f}%p" for c in p["conditions"]],
            "기간별 금리": rates, "기준": f"시뮬레이션 {simulation.get_sim_state()['step']}주차",
            "중도해지 이율(12개월 기본금리 기준 예시)": et,
            "중도해지 안내": "만기 전 해지 시 약정금리 대신 경과 기간별 중도해지 이율이 적용됩니다. 표의 이율은 가상 상품에 대한 연구용 가정입니다."}


# ------------------------------------------------------------------ customer tools
def t_my_summary(ctx: ToolContext, a: dict) -> dict:
    cid = ctx.customer_id
    fs = customer_analysis.financial_summary(cid, _today())
    _add_action(ctx, {"label": "내 금융 현황 보기", "tab": "내 금융"})
    return {"기준일": _today().isoformat(), "금융 요약": _summary(fs), "정기예금": _deposits(fs),
            "여유자금 계산": customer_analysis.idle_funds_explanation(fs)}


def t_my_cashflow(ctx: ToolContext, a: dict) -> dict:
    cid = ctx.customer_id
    fs = customer_analysis.financial_summary(cid, _today())
    cf = customer_analysis.get_cashflows(cid)[["month", "inflow", "outflow", "end_balance"]]
    cf = cf.assign(net=cf["inflow"] - cf["outflow"])
    _add_action(ctx, {"label": "내 금융 현황 보기", "tab": "내 금융"})
    return {"월별 입출금": cf.rename(columns={"month": "월", "inflow": "입금(원)", "outflow": "지출(원)", "end_balance": "월말 잔액(원)",
                                          "net": "순유입(원)"}).to_dict("records"),
            "월평균 입금(원)": round(fs["avg_inflow"]), "월평균 지출(원)": round(fs["avg_outflow"]),
            "월 저축률(%)": round(fs["savings_rate"] * 100, 1), "여유자금 연속 유지(개월)": fs["idle_months"],
            "금융 니즈": customer_analysis.financial_needs(cid, _today())}


def t_my_deposits(ctx: ToolContext, a: dict) -> dict:
    fs = customer_analysis.financial_summary(ctx.customer_id, _today())
    rules = [alerts.describe_rule(r) for r in alerts.list_rules(ctx.customer_id, "active") if r["rule_type"] == "maturity"]
    return {"기준일": _today().isoformat(), "정기예금": _deposits(fs), "설정된 만기 알림": rules}


def t_eligible_products(ctx: ToolContext, a: dict) -> dict:
    cid = ctx.customer_id
    cust = customer_analysis.get_customer(cid)
    fs = customer_analysis.financial_summary(cid, _today())
    amount = _amount(a.get("amount")) or customer_analysis.reference_amount(fs)
    pref = preferences.get(cid)["preferred_term"]
    rows = {}
    for term in config.DEPOSIT_TERMS:
        cmp = products.compare_for_customer(cust, amount, term, {"has_deposit_history": fs["has_deposit_history"]})
        for _, r in cmp.iterrows():
            e = rows.setdefault(r["product_id"], {"상품ID": r["product_id"], "상품명": r["상품명"], "가입 가능": r["가입 가능"],
                                                   "불가 사유": r["비고"] if not r["_eligible"] else "", "기간별 예상 적용금리(%)": {}})
            e["기간별 예상 적용금리(%)"][f"{term}개월"] = r["예상 적용금리(%)"]
            if term == pref:
                e[f"선호 기간 {pref}개월 세후 이자(원)"] = r["세후 예상이자(원)"]
    ok = [r for r in rows.values() if r["가입 가능"] == "가능"]
    no = [r for r in rows.values() if r["가입 가능"] != "가능"]
    _add_action(ctx, {"label": "정기예금 상품 비교", "tab": "상품"})
    return {"기준 금액(원)": amount, "기준 금액 설명": "여유자금 추정액(백만 원 단위 내림, 최소 100만 원) 또는 요청 금액",
            "가입 가능 상품": ok, "가입 불가 상품": no, "기준": f"시뮬레이션 {simulation.get_sim_state()['step']}주차 금리"}


def t_rate_alert(ctx: ToolContext, a: dict) -> dict:
    cid = ctx.customer_id
    term = _term(a.get("term_months"))
    try:
        threshold = float(a.get("threshold"))
    except (TypeError, ValueError):
        raise ToolError("기준 금리(%)가 필요합니다. 고객에게 몇 %인지 물어보세요.")
    pid = a.get("product_id") or None
    met, best = alerts.current_status_for_threshold(threshold, term, pid, cid)
    if met:
        return {"결과": "등록하지 않음 — 이미 조건을 충족합니다.", "현재 최고 기본금리(%)": best[2], "상품": best[1], "기간(개월)": term}
    try:
        r = alerts.register_rate_alert(cid, threshold, term, pid, source="chat", request_text=ctx.request_text)
    except ValueError as e:
        raise ToolError(str(e))
    rule = database.query_one("SELECT * FROM alert_rules WHERE rule_id=?", (r["rule_id"],))
    _add_action(ctx, {"label": "알림 설정 관리", "tab": "알림"})
    return {"결과": "이미 같은 조건이 등록되어 있습니다 (중복 등록 안 함)" if r["duplicate"] else "알림 조건을 저장했습니다",
            "rule_id": r["rule_id"], "조건": alerts.describe_rule(rule),
            "현재 최고 기본금리(%)": best[2] if best else None, "현재 최고 상품": best[1] if best else None,
            "확인 방식": "가상 금리 시뮬레이션에서 주 단위로 확인 (실시간 모니터링 아님)"}


def t_maturity_alert(ctx: ToolContext, a: dict) -> dict:
    days = int(a.get("days_before") or config.DEFAULT_MATURITY_ALERT_DAYS)
    try:
        r = alerts.register_maturity_alert(ctx.customer_id, days, source="chat", request_text=ctx.request_text)
    except ValueError as e:
        raise ToolError(str(e))
    _add_action(ctx, {"label": "알림 설정 관리", "tab": "알림"})
    return {"결과": "이미 같은 만기 알림이 등록되어 있습니다 (중복 등록 안 함)" if r["duplicate"] else "만기 알림을 저장했습니다",
            "rule_id": r["rule_id"], "알림 시점": f"만기 {days}일 전",
            "대상 예금": [{"상품명": d["product_name"], "잔액(원)": int(d["balance"]), "만기일": d["maturity_date"],
                       "만기까지(일)": d["days_to_maturity"]} for d in r["deposits"]],
            "확인 방식": "가상 날짜 기준으로 주 단위 확인 (실시간 모니터링 아님)"}


def t_better_alert(ctx: ToolContext, a: dict) -> dict:
    term = _term(a["term_months"]) if a.get("term_months") else None
    r = alerts.register_better_product_alert(ctx.customer_id, term, source="chat", request_text=ctx.request_text)
    _add_action(ctx, {"label": "알림 설정 관리", "tab": "알림"})
    return {"결과": "이미 같은 알림이 등록되어 있습니다 (중복 등록 안 함)" if r["duplicate"] else "더 유리한 상품 알림을 저장했습니다",
            "rule_id": r["rule_id"], "기간(개월)": r["term_months"], "현재 기준 예상 적용금리(%)": r["baseline"],
            "알림 조건": f"가입 가능 상품의 예상 적용금리가 기준보다 {config.BETTER_PRODUCT_MIN_IMPROVEMENT:.2f}%p 이상 높아지면",
            "확인 방식": "가상 금리 시뮬레이션에서 주 단위 확인 (실시간 모니터링 아님)"}


def t_list_alerts(ctx: ToolContext, a: dict) -> dict:
    rules = alerts.list_rules(ctx.customer_id)
    _add_action(ctx, {"label": "알림 설정 관리", "tab": "알림"})
    return {"알림 설정": [{"rule_id": r["rule_id"], "종류": alerts.RULE_TYPES.get(r["rule_type"], r["rule_type"]),
                       "조건": alerts.describe_rule(r), "상태": alerts.status_label(r)} for r in rules]}


def t_cancel_alert(ctx: ToolContext, a: dict) -> dict:
    try:
        rid = int(a.get("rule_id"))
    except (TypeError, ValueError):
        raise ToolError("해제할 알림의 rule_id가 필요합니다. 먼저 list_my_alerts로 확인하세요.")
    if not alerts.cancel_rule(rid, ctx.customer_id):
        raise ToolError("해제할 수 있는 알림이 아닙니다 (이미 해제되었거나 고객님의 알림이 아님).")
    from services import responses
    responses.record(ctx.customer_id, "alert_off", None, f"rule:{rid} (AI 대화)")
    return {"결과": "알림을 해제했습니다.", "rule_id": rid}


def t_update_prefs(ctx: ToolContext, a: dict) -> dict:
    vals = {}
    if a.get("preferred_term"):
        vals["preferred_term"] = _term(a["preferred_term"])
    if a.get("planned_use_amount") is not None:
        vals["planned_use_amount"] = int(a["planned_use_amount"])
    if a.get("planned_use_months") is not None:
        vals["planned_use_months"] = int(a["planned_use_months"])
    if a.get("nudge_opt_out") is not None:
        vals["nudge_opt_out"] = int(bool(a["nudge_opt_out"]))
    if not vals:
        raise ToolError("변경할 항목이 없습니다.")
    try:
        prefs = preferences.update(ctx.customer_id, source="ai_chat", **vals)
    except ValueError as e:
        raise ToolError(str(e))
    rec = recommend_for_customer(ctx.customer_id)
    return {"결과": "설정을 저장했습니다.", "현재 설정": preferences.describe(prefs), "선호 기간(개월)": prefs["preferred_term"],
            "맞춤 제안 수신 해제": prefs["nudge_opt_out"], "변경 후 추천": rec_to_dict(rec, include_early=False)}


def t_my_notifications(ctx: ToolContext, a: dict) -> dict:
    notes = alerts.notifications(ctx.customer_id)[: max(1, min(int(a.get("limit") or 5), 20))]
    _add_action(ctx, {"label": "알림함 열기", "tab": "알림"})
    return {"알림": [{"구분": alerts.SOURCE_LABELS.get(n["source_type"], n["source_type"]),
                    "종류": alerts.CATEGORY_LABELS.get(n["category"], n["category"]), "제목": n["title"], "내용": n["body"],
                    "가상일": n["sim_date"], "읽음": bool(n["is_read"])} for n in notes]}


# ------------------------------------------------------------------ proposals (version 3)
def t_current_proposal(ctx: ToolContext, a: dict) -> dict:
    p = ctx.proposal
    if p is None:
        raise ToolError("현재 상담 중인 맞춤 제안이 없습니다. 고객의 질문을 일반 상담으로 처리하세요.")
    if p.has_product:
        _add_action(ctx, {"label": f"관심상품 등록: {p.product_name}", "watch": p.product_id})
    return proposals.to_dict(p)


def t_my_interest(ctx: ToolContext, a: dict) -> dict:
    """Interest at the rate THIS customer could get (base + bonuses they meet now) for a product, amount and term."""
    pid = (a.get("product_id") or (ctx.proposal.product_id if ctx.proposal else "") or "").strip()
    if not pid or not products.get_product(pid):
        raise ToolError("상품(product_id)을 지정해 주세요.")
    term = _term(a.get("term_months"), ctx.proposal.term_months if ctx.proposal and ctx.proposal.term_months else 12)
    amount = _amount(a.get("amount")) or (ctx.proposal.amount if ctx.proposal and ctx.proposal.amount else None)
    if not amount:
        raise ToolError("예치 금액이 필요합니다.")
    cust = customer_analysis.get_customer(ctx.customer_id)
    fs = customer_analysis.financial_summary(ctx.customer_id, _today())
    cmp = products.compare_for_customer(cust, amount, term, {"has_deposit_history": fs["has_deposit_history"]})
    row = cmp[cmp["product_id"] == pid] if not cmp.empty else cmp
    name = products.get_product(pid)["product_name"]
    if row.empty:
        others = [f"{r['상품명']} ({r['예상 적용금리(%)']:.2f}%)" for _, r in cmp[cmp["_eligible"]].head(3).iterrows()] if not cmp.empty else []
        return {"결과": f"{name}에는 {term}개월 상품이 없습니다.", "상품ID": pid, "기간(개월)": term,
                "제공 기간(개월)": products.product_terms(pid), "같은 기간 가입 가능 상품": others}
    r = row.iloc[0]
    calc = products.calc_interest(amount, float(r["예상 적용금리(%)"]), term)
    return {"상품ID": pid, "상품명": name, "예치금액(원)": amount, "기간(개월)": term, "기본금리(%)": float(r["기본금리(%)"]),
            "우대금리(%p)": float(r["적용 가능 우대(%p)"]), "적용금리(%)": float(r["예상 적용금리(%)"]),
            "세전 이자(원)": calc["pre_tax_interest"], "이자소득세(원)": calc["tax"], "세후 이자(원)": calc["after_tax_interest"],
            "만기 수령액(원)": calc["maturity_amount"], "가입 가능": bool(r["_eligible"]), "비고": r["비고"],
            "기준": f"시뮬레이션 {simulation.get_sim_state()['step']}주차 금리 · 단리 · 이자소득세 15.4%"}


def t_nudge_status(ctx: ToolContext, a: dict) -> dict:
    cid = resolve_customer(ctx, a)
    rows = nudges.list_nudges(None, cid)
    out = []
    for n in rows:
        st = [s["label"] for s in responses.nudge_status(n) if s["done"]]
        out.append({"nudge_id": n["nudge_id"], "넛지 유형": alerts.NUDGE_TYPES[alerts.nudge_type_of_nudge(n)],
                    "상품": n["reasons"].get("product_name", ""), "금액(원)": n["amount"], "기간(개월)": n["term_months"],
                    "현재 단계": st[-1] if st else "", "완료 단계": st})
    return {"고객": customer_analysis.get_customer(cid)["name"], "넛지": out,
            "안내": "시연 중 기록된 반응이며 실제 마케팅 성과가 아닙니다. 가입 의향은 실제 가입이 아닙니다."}


# ------------------------------------------------------------------ registry
def _obj(props: dict, required: list | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or [], "additionalProperties": False}


CID = {"customer_id": {"type": "string", "description": "고객번호 (예: C0001)"},
       "name": {"type": "string", "description": "고객 이름 (예: 김하늘). 고객번호를 모를 때 사용"}}
TERM = {"type": "integer", "enum": config.DEPOSIT_TERMS, "description": "예치 기간(개월)"}
AMOUNT = {"type": "integer", "description": "금액(원). 예: 1,000만 원 = 10000000"}

TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("find_deposit_targets", "넛지 대상 고객 탐색",
         "정기예금 넛지(맞춤 제안) 대상 고객을 규칙 기반 관심도 점수 순으로 찾습니다. 마케팅 동의·가입 가능 상품·수신 해제·추천 계기를 반영해 넛지 가능 여부와 제한 사유를 함께 반환합니다.",
         _obj({"trigger": {"type": "string", "enum": ["any", "idle", "maturity", "surge"], "description": "신호 종류: any 전체, idle 여유자금, maturity 만기 30일 이내, surge 목돈 유입"},
               "include_blocked": {"type": "boolean", "description": "넛지 제한 고객도 포함할지"},
               "limit": {"type": "integer", "description": "최대 고객 수 (기본 10)"}}), t_find_targets, ("staff",)),
    Tool("search_customers", "조건 고객 검색",
         "조건으로 고객을 검색합니다: 여유자금 하한, 여유자금 유지 개월 수, 정기예금 만기(이번 달/다음 달 또는 N일 이내), 마케팅 동의, 이름, 등급.",
         _obj({"min_idle_funds": AMOUNT, "min_idle_months": {"type": "integer"},
               "maturity_month": {"type": "string", "enum": ["this_month", "next_month"], "description": "가상 기준일 기준 달력상 이번 달/다음 달 만기"},
               "maturity_within_days": {"type": "integer"}, "marketing_consent": {"type": "boolean"},
               "name": {"type": "string"}, "segment": {"type": "string", "enum": ["일반", "우수", "VIP"]},
               "sort_by": {"type": "string", "enum": ["idle_funds", "maturity", "score"]}, "limit": {"type": "integer"}}),
         t_search_customers, ("staff",)),
    Tool("get_customer_profile", "고객 금융분석",
         "한 고객의 기본정보, 잔액, 월평균 입출금, 여유자금 추정과 유지 기간, 정기예금 만기, 금융 니즈, 고객 설정, 마케팅 동의, 관심도 점수와 넛지 가능 여부를 조회합니다. 고객을 지정하지 않으면 직전 대화의 고객을 사용합니다.",
         _obj(CID), t_customer_profile, ("staff",)),
    Tool("recommend_deposit", "정기예금 추천",
         "고객에게 적합한 정기예금 상품·금액·기간·적용금리·세전/세후 이자·추천 이유·유동성과 중도해지 유의사항을 계산합니다. 기간이나 금액을 바꿔 다시 계산할 수 있습니다.",
         _obj({**CID, "term_months": TERM, "amount": AMOUNT}), t_recommend, ("staff",)),
    Tool("draft_nudge", "넛지 초안 작성",
         "고객에게 보낼 맞춤 메시지(넛지) 초안을 만들어 '검토 대기' 상태로 저장합니다. 발송·승인은 하지 않습니다. 마케팅 수신 미동의 또는 수신 해제 고객은 거절됩니다.",
         _obj({**CID, "tone": {"type": "string", "enum": list(nudges.TONES)}, "term_months": TERM, "amount": AMOUNT}),
         t_draft_nudge, ("staff",)),
    Tool("list_pending_nudges", "검토 대기 넛지 조회", "직원 승인을 기다리는 넛지 초안 목록을 조회합니다.", _obj(CID), t_pending_nudges, ("staff",)),
    Tool("search_products", "상품 검색", "가상 정기예금 상품을 키워드·기간·최소 기본금리로 검색합니다.",
         _obj({"keyword": {"type": "string"}, "term_months": TERM, "min_rate": {"type": "number"}}), t_search_products, ("staff",)),
    Tool("compare_products", "상품 비교",
         "기간별 정기예금 상품을 비교합니다. 고객을 지정하면 그 고객의 가입 가능 여부와 예상 적용금리·세후 이자를 계산합니다.",
         _obj({**CID, "term_months": TERM, "amount": AMOUNT}), t_compare, ("staff",)),
    Tool("compare_deposit_products", "상품 비교",
         "내 조건(나이·우대조건·금액)으로 정기예금 상품의 예상 적용금리와 세후 이자, 가입 가능 여부를 비교합니다.",
         _obj({"term_months": TERM, "amount": AMOUNT}), t_compare, ("customer",)),
    Tool("calculate_interest", "이자 계산",
         "정기예금 예상 이자(세전·세금·세후)를 계산합니다. 금리는 고객이 직접 말했거나 도구 결과에 있는 값만 사용하고, 모르면 product_id로 시뮬레이션 기본금리를 조회합니다.",
         _obj({"amount": AMOUNT, "term_months": TERM, "rate": {"type": "number", "description": "연 금리(%)"},
               "product_id": {"type": "string"}, "method": {"type": "string", "enum": ["simple", "monthly_compound"]}},
              ["amount", "term_months"]), t_calc_interest),
    Tool("get_product_info", "상품 정보·중도해지 조회",
         "상품 설명, 가입 대상·금액, 우대조건, 기간별 금리, 중도해지 이율(가상 상품 가정)을 조회합니다.",
         _obj({"product_id": {"type": "string"}, "product_name": {"type": "string"}}), t_product_info),
    Tool("get_my_financial_summary", "내 금융현황 조회", "내 잔액, 월평균 입출금, 여유자금 추정과 계산 방식, 보유 정기예금을 조회합니다.",
         _obj({}), t_my_summary, ("customer",)),
    Tool("analyze_my_cashflow", "입출금 분석", "최근 6개월 월별 입금·지출·순유입, 저축률, 여유자금 유지 기간, 금융 니즈를 분석합니다.",
         _obj({}), t_my_cashflow, ("customer",)),
    Tool("get_my_deposits", "보유 예금·만기 조회", "보유 정기예금과 만기일, 설정된 만기 알림을 조회합니다.", _obj({}), t_my_deposits, ("customer",)),
    Tool("recommend_for_me", "맞춤 정기예금 추천",
         "내 여유자금·만기·선호 기간·지출 계획을 반영해 정기예금 상품·금액·기간·세후 이자·추천 이유·유의사항을 계산합니다. '24개월로 하면?' 같은 질문은 term_months로 다시 계산합니다.",
         _obj({"term_months": TERM, "amount": AMOUNT}), t_recommend, ("customer",)),
    Tool("find_eligible_products", "가입 가능 상품 찾기", "내 여유자금(또는 지정 금액)으로 가입할 수 있는 정기예금 상품과 기간별 예상 적용금리를 찾습니다.",
         _obj({"amount": AMOUNT}), t_eligible_products, ("customer",)),
    Tool("create_rate_alert", "금리 알림 등록",
         "'12개월 정기예금 금리가 3.3%를 넘으면 알려줘' 같은 요청을 저장합니다. 이미 충족했거나 같은 조건이 있으면 새로 등록하지 않습니다. 기준 금리를 모르면 호출하지 말고 고객에게 물어보세요.",
         _obj({"threshold": {"type": "number", "description": "기준 연 금리(%)"}, "term_months": TERM,
               "product_id": {"type": "string", "description": "특정 상품만 볼 때 (생략 시 가입 가능 상품 중 최고 금리)"}}, ["threshold"]),
         t_rate_alert, ("customer",)),
    Tool("create_maturity_alert", "만기 알림 등록", "'내 정기예금이 만기되기 일주일 전에 알려줘' 같은 요청을 저장합니다 (기본 7일 전).",
         _obj({"days_before": {"type": "integer", "description": "만기 며칠 전 (1~60)"}}), t_maturity_alert, ("customer",)),
    Tool("create_better_product_alert", "더 유리한 상품 알림 등록",
         "'나에게 더 적합한 예금상품이 나오면 알려줘' 요청을 저장합니다. 현재 내가 받을 수 있는 최고 예상 적용금리를 기준으로 0.10%p 이상 좋아지면 알립니다.",
         _obj({"term_months": TERM}), t_better_alert, ("customer",)),
    Tool("list_my_alerts", "내 알림 설정 조회", "내가 요청한 알림 조건과 상태를 조회합니다.", _obj({}), t_list_alerts, ("customer",)),
    Tool("cancel_my_alert", "알림 해제", "내 알림 조건 하나를 해제합니다.", _obj({"rule_id": {"type": "integer"}}, ["rule_id"]),
         t_cancel_alert, ("customer",)),
    Tool("update_my_preferences", "선호·자금계획 변경",
         "선호 예치 기간, 예정 지출(금액·몇 개월 후), 맞춤 제안 수신 해제를 저장하고 변경된 추천을 반환합니다. 예정 지출을 지우려면 금액 0을 넣습니다.",
         _obj({"preferred_term": TERM, "planned_use_amount": AMOUNT, "planned_use_months": {"type": "integer"},
               "nudge_opt_out": {"type": "boolean"}}), t_update_prefs, ("customer",)),
    Tool("get_my_notifications", "알림함 조회", "내 알림함(요청 알림·맞춤 제안)의 최근 알림을 조회합니다.",
         _obj({"limit": {"type": "integer"}}), t_my_notifications, ("customer",)),
    Tool("get_current_proposal", "상담 중인 맞춤 제안 조회",
         "고객이 메인 화면의 '오늘의 맞춤 금융 제안'에서 상담을 시작한 제안의 발생 사유, 상품, 금액, 기간, 적용금리, 세전·세후 이자, 추천 이유, 유의사항, 중도해지 시 예시를 조회합니다.",
         _obj({}), t_current_proposal, ("customer",)),
    Tool("calculate_my_interest", "내 적용금리로 이자 계산",
         "특정 상품을 내 우대조건을 반영한 적용금리로 계산합니다. '1,000만 원만 넣으면?', '6개월이면?' 같은 질문에 사용합니다. 생략한 값은 상담 중인 제안의 상품·금액·기간을 씁니다.",
         _obj({"product_id": {"type": "string"}, "amount": AMOUNT, "term_months": TERM}), t_my_interest, ("customer",)),
    Tool("get_nudge_status", "넛지 진행 상태 조회",
         "고객별 넛지의 진행 단계(검토 대기 → 승인 → 고객 화면 표시 → 고객 열람 → 상품 상세정보 조회 → 추가 AI 상담 → 가입 의향 / 추천 거절)를 조회합니다.",
         _obj(CID), t_nudge_status, ("staff",)),
]}


def tools_for(audience: str) -> list[Tool]:
    return [t for t in TOOLS.values() if audience in t.audience]


def run_tool(ctx: ToolContext, name: str, args: dict | None) -> tuple[dict, bool]:
    """Execute one tool for the given context. Returns (result, is_error) and records the call in ctx.trace."""
    args = dict(args or {})
    tool = TOOLS.get(name)
    if tool is None or ctx.audience not in tool.audience:
        result, ok = {"오류": f"사용할 수 없는 도구입니다: {name}"}, False
    else:
        if ctx.audience == "customer":
            args.pop("customer_id", None)
            args.pop("name", None)
        try:
            result, ok = clean(tool.handler(ctx, args)), True
        except ToolError as e:
            result, ok = {"오류": str(e)}, False
        except Exception as e:  # unexpected: report to the model, keep the app running
            result, ok = {"오류": f"처리 중 오류가 발생했습니다 ({type(e).__name__})"}, False
    ctx.trace.append({"tool": name, "label": tool.label if tool else name, "input": args, "ok": ok,
                      "summary": result.get("오류") or result.get("결과") or ""})
    return result, not ok


def tool_specs(audience: str) -> list[dict]:
    """Provider-neutral specs: name, description, JSON schema."""
    return [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools_for(audience)]
