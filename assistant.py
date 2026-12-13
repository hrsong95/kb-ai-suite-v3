"""Customer-facing AI financial assistant (KB AI 고도화 시연).

Two modes, same tools (services/tools.py):
  * LLM mode (Anthropic / OpenAI / local key configured): the LLM understands the request, calls the tools it
    needs (look-ups, calculations, alert registration, preference updates) and explains the results.
  * Demo mode (no key, or the LLM call failed): a rule-based router picks the tool and a pre-written template
    formats the answer. These answers are labelled "데모 응답".
Numbers always come from the tools, never from the LLM. The customer can only reach their own data.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from core import config, database
from core.utils import fmt_krw_short, parse_krw_amount, parse_rate, parse_term_months
from services import alerts, customer_analysis, preferences, products, proposals, responses, simulation, tools
from services.llm.agent import fallback_note, run_agent
from services.llm.base import LLMProvider, LLMResponse
from services.llm.demo_provider import DemoProvider


def system_prompt(cust: dict) -> str:
    return f"""당신은 KAIST Finance MBA 연구용 프로토타입의 '고객용 AI 금융비서'입니다. 실제 KB국민은행 서비스가 아닙니다.
현재 시연 로그인 고객: {cust['name']}님 ({cust['age']}세). 가상 기준일: {simulation.sim_date().isoformat()} (시뮬레이션 {simulation.get_sim_state()['step']}주차).

원칙
- 잔액·여유자금·금리·이자·가입 가능 여부·추천은 반드시 도구로 확인하고, 도구 결과에 있는 수치만 사용하세요. 금리·금액·상품을 추정하거나 지어내지 마세요.
- 이자 계산은 calculate_interest 또는 추천·비교 도구 결과를 사용하세요. 금리를 모르면 도구로 조회하세요.
- "~하면 알려줘" 요청은 create_rate_alert / create_maturity_alert / create_better_product_alert로 저장하세요. 필수 값(예: 기준 금리)이 없으면 먼저 물어보세요. 알림은 가상 시뮬레이션에서 확인되며 실시간 모니터링이 아니라고 안내하세요.
- 고객이 선호 기간이나 예정 지출(예: 6개월 후 1,000만 원 사용)을 말하면 update_my_preferences로 저장하고 바뀐 추천을 설명하세요. "24개월로 하면?" 같은 가정 질문은 저장하지 말고 recommend_for_me(term_months)로 계산만 하세요.
- 실제 가입·이체·해지 같은 거래는 실행할 수 없습니다. 관심상품 등록·가입 의향 표시는 앱 버튼으로 기록할 수 있다고 안내하세요 (가입 의향은 실제 가입이 아님).
- 투자 권유, 확정 수익·원금 보장 같은 단정 표현은 쓰지 마세요. 최종 결정은 고객이 합니다.
- 다른 고객의 정보는 조회할 수 없습니다. 모든 데이터는 가상 데이터이고 금리는 시뮬레이션 값입니다.
- 한국어 해요체로 핵심부터 간결하게 답하세요. 비교는 마크다운 표, 금액은 원 단위 쉼표를 쓰세요. 추천할 때는 이유와 중도해지·유동성 유의사항을 짧게 덧붙이세요."""


@dataclass
class AssistantReply:
    text: str
    response: LLMResponse
    intent: str
    actions: list = field(default_factory=list)      # [{"label":..., "tab":...}] or {"label":..., "watch": pid}
    follow_ups: list = field(default_factory=list)
    pending: dict | None = None
    trace: list = field(default_factory=list)        # tool calls (Korean labels) for the "확인한 데이터" note


INTENT_LABELS = {
    "rate_alert": "금리 알림 등록", "maturity_alert": "만기 알림 등록", "better_alert": "더 유리한 상품 알림 등록",
    "alerts_list": "알림 조건 조회", "alert_cancel": "알림 해제", "maturity": "만기 확인", "interest_calc": "이자 계산",
    "idle_funds": "여유자금 분석", "cashflow": "입출금 분석", "recommend": "상품 추천", "whatif_term": "기간 변경 추천",
    "compare": "상품 비교", "eligible": "가입 가능 상품", "early_termination": "중도해지 안내", "preference": "선호·자금계획 변경",
    "opt_out": "맞춤 제안 수신 설정", "my_assets": "금융현황 조회", "notifications": "알림함 조회", "general": "일반 질의", "llm": "LLM 도구 호출",
    "proposal_detail": "맞춤 제안 상세", "proposal_why": "맞춤 제안 추천 이유", "proposal_amount": "맞춤 제안 금액 변경 계산",
    "proposal_term": "맞춤 제안 기간 변경 비교", "proposal_early": "맞춤 제안 중도해지 안내", "proposal_rate_alert": "맞춤 제안 금리 알림",
}
TOOL_INTENT = {"create_rate_alert": "rate_alert", "create_maturity_alert": "maturity_alert", "create_better_product_alert": "better_alert",
               "list_my_alerts": "alerts_list", "cancel_my_alert": "alert_cancel", "get_my_deposits": "maturity",
               "calculate_interest": "interest_calc", "get_my_financial_summary": "idle_funds", "analyze_my_cashflow": "cashflow",
               "recommend_for_me": "recommend", "compare_deposit_products": "compare", "find_eligible_products": "eligible",
               "get_product_info": "early_termination", "update_my_preferences": "preference", "get_my_notifications": "notifications",
               "get_current_proposal": "proposal_detail", "calculate_my_interest": "proposal_amount"}


def _has(t: str, *words: str) -> bool:
    return any(w in t for w in words)


def detect_intent(text: str, pending: dict | None = None) -> str:
    t = text.replace(" ", "")
    term = parse_term_months(text)
    if pending and pending.get("intent") == "rate_alert" and parse_rate(text) is not None:
        return "rate_alert"
    if _has(t, "맞춤제안", "넛지", "마케팅알림") and _has(t, "그만", "받지않", "안받", "끄", "해제", "다시받", "켜"):
        return "opt_out"
    if "알림" in t and _has(t, "해제", "취소", "끄", "삭제", "그만"):
        return "alert_cancel"
    if _has(t, "알림조건", "설정한알림", "내알림", "알림목록", "알림확인", "알림설정보여", "등록한알림"):
        return "alerts_list"
    if "만기" in t and _has(t, "알려", "알림"):
        return "maturity_alert"
    if _has(t, "더유리", "더적합", "더좋은", "더나은", "더높은상품") and _has(t, "알려", "알림", "나오면", "생기면"):
        return "better_alert"
    if _has(t, "알려", "알림") and _has(t, "금리", "%", "이율", "퍼센트"):
        return "rate_alert"
    if _has(t, "가입할수있는", "가입가능한", "가입할만한", "들수있는"):
        return "eligible"
    if _has(t, "중도해지", "해지하면", "깨면", "중간에찾", "만기전에찾", "만기전해지"):
        return "early_termination"
    if re.search(r"\d+\s*개월\s*(후|뒤)", text) and _has(t, "쓸", "사용", "필요", "나갈", "써야"):
        return "preference"
    if term and _has(t, "선호", "설정", "바꿔", "변경", "로해줘", "으로해줘", "저장"):
        return "preference"
    if term and _has(t, "하면", "이면", "로는", "으로는", "라면", "으로하면", "로하면"):
        return "whatif_term"
    if "만기" in t:
        return "maturity"
    if _has(t, "지출", "소비", "수입", "입출금내역", "저축률", "씀씀이", "가계부", "현금흐름"):
        return "cashflow"
    if "이자" in t and (_has(t, "얼마", "계산") or parse_krw_amount(text) is not None):
        return "interest_calc"
    if _has(t, "여유자금", "남는돈", "놀고있는", "쓰지않는돈", "여윳돈"):
        return "idle_funds"
    if _has(t, "알림함", "받은알림", "새알림", "온알림"):
        return "notifications"
    if _has(t, "추천", "어떤상품", "가입하는게", "맞는상품", "적합한"):
        return "recommend"
    if _has(t, "비교", "금리높은", "금리가높은", "상품금리", "금리알려", "금리얼마", "현재금리", "금리조회"):
        return "compare"
    if _has(t, "자산", "잔액", "내계좌", "금융현황", "얼마있"):
        return "my_assets"
    return "general"


# ------------------------------------------------------------------ demo-mode formatting (template answers)
def _won(x) -> str:
    return f"{int(x):,}원" if x is not None else "-"


def _rec_text(r: dict, cust: dict, prefix: str = "") -> str:
    if not r.get("추천 가능"):
        return prefix + "현재 데이터 기준으로는 정기예금을 먼저 제안드리기 어려워요.\n\n" + "\n".join(f"- {x}" for x in r.get("사유", []))
    lines = [prefix + f"{cust['name']}님의 금융 현황을 기준으로 계산했어요.\n",
             f"**추천: {r['상품명']} {r['기간(개월)']}개월 · {fmt_krw_short(r['예치 제안 금액(원)'])}**",
             f"- 예상 적용금리 연 {r['예상 적용금리(%)']:.2f}% (기본 {r['기본금리(%)']:.2f}% + 우대 {r['우대금리(%p)']:.2f}%p)",
             f"- 세전 이자 {_won(r['세전 이자(원)'])} − 이자소득세 {_won(r['이자소득세(원)'])} = **세후 약 {_won(r['세후 이자(원)'])}**",
             "\n**추천 이유**"] + [f"- {x}" for x in r["추천 이유"]]
    if r.get("유의사항"):
        lines += ["\n**유의사항**"] + [f"- {x}" for x in r["유의사항"]]
    lines.append(f"\n금리는 {r['기준 금리 시점']} 기준이며 변동될 수 있어요. 가입 여부는 고객님께서 직접 결정하시면 됩니다.")
    return "\n".join(lines)


def _table(rows: list[dict], cols: list[tuple[str, str, str]]) -> str:
    """cols: (header, key, kind) kind: pct | won | text"""
    def cell(v, kind):
        if v is None:
            return "-"
        return f"{float(v):.2f}%" if kind == "pct" else (f"{int(v):,}원" if kind == "won" else str(v))
    head = "| " + " | ".join(h for h, _, _ in cols) + " |\n|" + "---|" * len(cols)
    return head + "\n" + "\n".join("| " + " | ".join(cell(r.get(k), kind) for _, k, kind in cols) + " |" for r in rows)


def _demo(ctx: tools.ToolContext, cust: dict, intent: str, text: str, pending: dict | None) -> tuple[str, list, dict | None]:
    """Returns (markdown, follow_ups, new_pending). Calls the same tools the LLM would call."""
    def call(name, args=None):
        return tools.run_tool(ctx, name, args or {})

    term = parse_term_months(text)
    term = term if term in config.DEPOSIT_TERMS else None
    amount = parse_krw_amount(text)

    if intent == "rate_alert":
        parsed = alerts.parse_alert_request(text)
        t = parsed["term_months"] or (pending or {}).get("term_months") or 12
        t = t if t in config.DEPOSIT_TERMS else 12
        if parsed["threshold"] is None:
            best = products.best_rate(t, customer_id=ctx.customer_id)
            cur = f" 지금 가입 가능한 상품 중 {t}개월 최고 기본금리는 {best[1]} 연 {best[2]:.2f}%예요." if best else ""
            base = best[2] if best else 3.0
            return (f"좋아요. 몇 % 이상이 되면 알려드릴까요?{cur} (예: \"{base + 0.3:.1f}%\")",
                    [f"{base + 0.3:.1f}%", f"{base + 0.5:.1f}%"], {"intent": "rate_alert", "term_months": t})
        r, err = call("create_rate_alert", {"threshold": parsed["threshold"], "term_months": t, "product_id": parsed["product_id"]})
        if err:
            return r["오류"], [], None
        if r["결과"].startswith("등록하지 않음"):
            return (f"현재 {r['상품']} {t}개월 기본금리가 이미 연 {r['현재 최고 기본금리(%)']:.2f}%로 요청하신 {parsed['threshold']:.2f}% 이상이에요. "
                    "알림은 등록하지 않았어요. 지금 상품을 비교해 보시겠어요?", ["정기예금 금리 비교해줘"], None)
        cur = f"- 현재: {r['현재 최고 상품']} 연 {r['현재 최고 기본금리(%)']:.2f}%\n" if r.get("현재 최고 기본금리(%)") else ""
        return (f"{r['결과']}.\n\n- 조건: **{r['조건']}**\n{cur}\n조건이 충족되면 알림함으로 알려드릴게요. "
                "이 프로토타입은 실제 실시간 금리가 아니라 가상 금리 시뮬레이션을 주 단위로 확인해요.",
                ["내 알림 설정 보여줘", "나에게 더 적합한 예금상품이 나오면 알려줘"], None)

    if intent == "maturity_alert":
        days = alerts.parse_days_before(text)
        r, err = call("create_maturity_alert", {"days_before": days})
        if err:
            return r["오류"], ["내 여유자금으로 가입할 수 있는 상품을 찾아줘"], None
        deps = "\n".join(f"- {d['상품명']} {_won(d['잔액(원)'])} · 만기 {d['만기일']} (D-{d['만기까지(일)']})" for d in r["대상 예금"])
        return (f"{r['결과']}.\n\n- 알림 시점: **{r['알림 시점']}**\n{deps}\n\n가상 날짜가 해당 시점에 도달하면 알림함으로 한 번 알려드려요 (실시간 아님).",
                ["만기 자금으로 들 만한 상품 추천해줘", "내 알림 설정 보여줘"], None)

    if intent == "better_alert":
        r, _ = call("create_better_product_alert", {"term_months": term})
        return (f"{r['결과']}.\n\n- 기준: {r['기간(개월)']}개월 · 현재 고객님이 받을 수 있는 최고 예상 적용금리 **연 {r['현재 기준 예상 적용금리(%)']:.2f}%**\n"
                f"- 조건: {r['알림 조건']}\n\n가상 금리 시뮬레이션에서 확인하며, 같은 상품·금리로는 다시 알리지 않아요.",
                ["내 알림 설정 보여줘", "12개월 정기예금 금리가 3.3%를 넘으면 알려줘"], None)

    if intent == "alerts_list":
        r, _ = call("list_my_alerts")
        if not r["알림 설정"]:
            return "아직 등록된 알림이 없어요. 예: \"12개월 정기예금 금리가 3.3%를 넘으면 알려줘\"", ["12개월 정기예금 금리가 3.3%를 넘으면 알려줘"], None
        return "등록하신 알림이에요.\n\n" + "\n".join(f"- [{x['rule_id']}] {x['조건']} → **{x['상태']}**" for x in r["알림 설정"]) + \
            "\n\n해제하려면 \"N번 알림 해제해줘\"라고 말하거나 알림 탭에서 해제할 수 있어요.", [], None

    if intent == "alert_cancel":
        m = re.search(r"(\d+)\s*번", text)
        if m:
            r, err = call("cancel_my_alert", {"rule_id": int(m.group(1))})
            return (r["오류"] if err else f"{m.group(1)}번 알림을 해제했어요."), ["내 알림 설정 보여줘"], None
        r, _ = call("list_my_alerts")
        active = [x for x in r["알림 설정"] if x["상태"] in ("대기 중", "모니터링 중")]
        if not active:
            return "해제할 수 있는 알림이 없어요.", [], None
        return "어떤 알림을 해제할까요?\n\n" + "\n".join(f"- [{x['rule_id']}] {x['조건']}" for x in active), \
            [f"{x['rule_id']}번 알림 해제해줘" for x in active[:3]], None

    if intent == "opt_out":
        on = not any(w in text.replace(" ", "") for w in ("다시받", "켜"))
        r, _ = call("update_my_preferences", {"nudge_opt_out": on})
        msg = ("은행의 맞춤 제안(마케팅 넛지)을 받지 않도록 설정했어요. 고객님이 직접 요청한 금리·만기 알림은 계속 받으실 수 있어요."
               if on else "은행의 맞춤 제안을 다시 받도록 설정했어요. 직원이 검토·승인한 제안만 알림함에 표시돼요.")
        return msg, ["내 알림 설정 보여줘"], None

    if intent == "eligible":
        r, _ = call("find_eligible_products", {"amount": amount})
        rows = [{"상품명": x["상품명"], **{k: v for k, v in x["기간별 예상 적용금리(%)"].items()}} for x in r["가입 가능 상품"]]
        terms = [f"{t}개월" for t in config.DEPOSIT_TERMS]
        no = "\n".join(f"- {x['상품명']}: {x['불가 사유']}" for x in r["가입 불가 상품"])
        return (f"**{fmt_krw_short(r['기준 금액(원)'])}** 기준으로 가입할 수 있는 정기예금이에요 (예상 적용금리, {r['기준']}).\n\n"
                + _table(rows, [("상품", "상품명", "text")] + [(t, t, "pct") for t in terms])
                + (f"\n\n가입이 어려운 상품\n{no}" if no else "") + "\n\n기준 금액은 여유자금 추정액이에요.",
                ["나에게 맞는 정기예금 추천해줘", "24개월로 하면 어떻게 돼?"], None)

    if intent == "early_termination":
        rec, _ = call("recommend_for_me")
        pid = rec.get("상품ID") or "DP01"
        p, _ = call("get_product_info", {"product_id": pid})
        rows = "\n".join(f"| {x['경과 기간']} | 연 {x['중도해지 이율(%)']:.2f}% |" for x in p["중도해지 이율(12개월 기본금리 기준 예시)"])
        ex = ""
        if rec.get("중도해지 시 예시"):
            ex = "\n\n**추천 상품 기준 예시** (" + _won(rec["예치 제안 금액(원)"]) + ")\n" + "\n".join(
                f"- {x['해지 시점']}: 연 {x['적용 이율(%)']:.2f}% → 세후 이자 {_won(x['세후 이자(원)'])}" for x in rec["중도해지 시 예시"])
        return (f"정기예금을 만기 전에 해지하면 약정금리 대신 **중도해지 이율**이 적용돼 이자가 크게 줄어들어요.\n\n"
                f"**{p['상품명']}** 경과 기간별 중도해지 이율 (12개월 기본금리 기준)\n\n| 경과 기간 | 적용 이율 |\n|---|---|\n{rows}{ex}\n\n"
                "표의 이율은 가상 상품에 대한 연구용 가정이에요. 곧 쓸 돈이 있다면 기간을 짧게 하거나 일부만 예치하는 방법도 있어요.",
                ["6개월 후에 500만 원 쓸 예정이야", "6개월로 하면 어떻게 돼?"], None)

    if intent == "preference":
        args = {}
        m = re.search(r"(\d+)\s*개월\s*(후|뒤)", text)
        if m and amount:
            args.update(planned_use_months=int(m.group(1)), planned_use_amount=amount)
        elif term:
            args["preferred_term"] = term
        if not args:
            return "어떤 설정을 바꿀까요? 예: \"선호 기간을 6개월로 바꿔줘\", \"6개월 후에 1,000만 원 쓸 예정이야\"", [], None
        r, err = call("update_my_preferences", args)
        if err:
            return r["오류"], [], None
        return _rec_text(r["변경 후 추천"], cust, f"설정을 저장했어요: **{r['현재 설정']}**\n\n바뀐 설정으로 추천을 다시 계산했어요.\n\n"), \
            ["12개월로 하면 어떻게 돼?", "중도해지하면 어떻게 돼?"], None

    if intent == "whatif_term":
        r, err = call("recommend_for_me", {"term_months": term, "amount": amount})
        if err:
            return r["오류"], [], None
        return _rec_text(r, cust, f"{term}개월로 가정해 계산했어요 (저장된 설정은 바꾸지 않았어요).\n\n"), \
            [f"선호 기간을 {term}개월로 저장해줘", "중도해지하면 어떻게 돼?"], None

    if intent == "maturity":
        r, _ = call("get_my_deposits")
        if not r["정기예금"]:
            return "현재 보유 중인 정기예금이 없어요.", ["내 여유자금으로 가입할 수 있는 상품을 찾아줘"], None
        lines = "\n".join(f"- {d['상품명']} {_won(d['잔액(원)'])} · 만기 {d['만기일']} " +
                          (f"(D-{d['만기까지(일)']})" if d["상태"] == "보유 중" else "(만기 후 재예치 전)") for d in r["정기예금"])
        al = ("\n\n설정된 만기 알림: " + ", ".join(r["설정된 만기 알림"])) if r["설정된 만기 알림"] else ""
        return f"보유하신 정기예금의 만기 일정이에요 (가상 기준일 {r['기준일']}).\n\n{lines}{al}", \
            ["내 정기예금이 만기되기 일주일 전에 알려줘", "만기 자금으로 들 만한 상품 추천해줘"], None

    if intent == "cashflow":
        r, _ = call("analyze_my_cashflow")
        rows = r["월별 입출금"]
        needs = "\n".join(f"- **{n['need']}**: {n['detail']}" for n in r["금융 니즈"])
        return ("최근 6개월 입출금을 분석했어요 (가상 데이터).\n\n"
                + _table(rows, [("월", "월", "text"), ("입금", "입금(원)", "won"), ("지출", "지출(원)", "won"), ("순유입", "순유입(원)", "won")])
                + f"\n\n- 월평균 입금 {_won(r['월평균 입금(원)'])} / 지출 {_won(r['월평균 지출(원)'])} · 저축률 약 {r['월 저축률(%)']:.0f}%\n"
                f"- 여유자금이 {r['여유자금 연속 유지(개월)']}개월 연속 입출금 계좌에 머물렀어요.\n\n**확인된 금융 니즈**\n{needs}",
                ["여유자금이 얼마나 돼?", "나에게 맞는 정기예금 추천해줘"], None)

    if intent == "interest_calc":
        rec, _ = call("recommend_for_me", {"term_months": term, "amount": amount})
        if not rec.get("추천 가능"):
            cmp, _ = call("compare_deposit_products", {"term_months": term or 12, "amount": amount or 10_000_000})
            best = next((x for x in cmp["비교"] if x["가입 가능"] == "가능"), None)
            if not best:
                return "가입 가능한 상품을 찾지 못했어요.", [], None
            rec = {"상품명": best["상품명"], "기간(개월)": cmp["기간(개월)"], "예치 제안 금액(원)": cmp["기준 금액(원)"],
                   "예상 적용금리(%)": best["예상 적용금리(%)"], "상품ID": best["product_id"]}
        calc, err = call("calculate_interest", {"amount": rec["예치 제안 금액(원)"], "term_months": rec["기간(개월)"], "rate": rec["예상 적용금리(%)"]})
        if err:
            return calc["오류"], [], None
        return (f"**{rec['상품명']} · {fmt_krw_short(calc['예치금액(원)'])} · {calc['기간(개월)']}개월 · 연 {calc['연 금리(%)']:.2f}%** 기준이에요 (단리).\n\n"
                f"- 세전 이자: {_won(calc['세전 이자(원)'])}\n- 이자소득세(15.4%): {_won(calc['이자소득세 15.4%(원)'])}\n"
                f"- **세후 이자: {_won(calc['세후 이자(원)'])}**\n- 만기 수령액: {_won(calc['만기 수령액(원)'])}\n\n"
                "금리는 시뮬레이션 기준이며 가입 시점에 따라 달라질 수 있어요.", ["24개월로 하면 어떻게 돼?", "다른 상품이랑 비교해줘"], None)

    if intent == "idle_funds":
        r, _ = call("get_my_financial_summary")
        rows = "\n".join(f"- {x['항목']}: {_won(x['금액'])}" for x in r["여유자금 계산"][:4])
        s = r["금융 요약"]
        return (f"여유자금은 이렇게 추정했어요 (연구용 가정).\n\n{rows}\n\n생활비 {config.EMERGENCY_RESERVE_MONTHS}개월분은 입출금 계좌에 남기고, "
                f"나머지 약 **{fmt_krw_short(s['여유자금 추정(원)'])}**을 여유자금으로 봤어요. "
                f"최근 {s['여유자금 연속 유지(개월)']}개월 동안 이 수준의 여유자금이 계좌에 머물렀어요.",
                ["내 여유자금으로 가입할 수 있는 상품을 찾아줘", "이 돈으로 정기예금 들면 이자 얼마야?"], None)

    if intent == "notifications":
        r, _ = call("get_my_notifications", {"limit": 5})
        if not r["알림"]:
            return "아직 받은 알림이 없어요.", [], None
        return "최근 알림이에요.\n\n" + "\n".join(f"- [{x['구분']}] {x['제목']} ({x['가상일']})" for x in r["알림"]), [], None

    if intent == "recommend":
        r, _ = call("recommend_for_me", {"term_months": term, "amount": amount})
        f = [f"{r.get('기간(개월)', 12)}개월 정기예금 금리가 {r.get('예상 적용금리(%)', 3.0) + 0.3:.1f}%를 넘으면 알려줘",
             "24개월로 하면 어떻게 돼?", "중도해지하면 어떻게 돼?"] if r.get("추천 가능") else ["정기예금 금리 비교해줘"]
        return _rec_text(r, cust), f, None

    if intent == "compare":
        r, _ = call("compare_deposit_products", {"term_months": term, "amount": amount})
        return (f"**{r['기간(개월)']}개월 정기예금 비교** ({r['기준']}, {fmt_krw_short(r['기준 금액(원)'])} 기준)\n\n"
                + _table(r["비교"][:6], [("상품", "상품명", "text"), ("기본", "기본금리(%)", "pct"), ("예상 적용", "예상 적용금리(%)", "pct"),
                                       ("세후 이자", "세후 예상이자(원)", "won"), ("가입", "가입 가능", "text")])
                + "\n\n예상 적용금리는 고객님이 지금 충족할 수 있는 우대조건을 반영한 값이에요.",
                [f"{r['기간(개월)']}개월 금리가 3.5% 넘으면 알려줘", "나에게 맞는 정기예금 추천해줘"], None)

    if intent == "my_assets":
        r, _ = call("get_my_financial_summary")
        s = r["금융 요약"]
        return (f"{cust['name']}님의 금융 현황이에요 (가상 데이터, {r['기준일']}).\n\n"
                f"- 입출금 {fmt_krw_short(s['입출금 잔액(원)'])} · 정기예금 {fmt_krw_short(s['정기예금 잔액(원)'])} · 적금 {fmt_krw_short(s['적금 잔액(원)'])}\n"
                f"- 대출 {fmt_krw_short(s['대출 잔액(원)'])}\n- 월평균 입금 {fmt_krw_short(s['월평균 입금(원)'])} / 지출 {fmt_krw_short(s['월평균 지출(원)'])}",
                ["여유자금이 얼마나 돼?", "최근 지출 패턴 분석해줘"], None)

    return "", ["나에게 맞는 정기예금 추천해줘", "여유자금이 얼마나 돼?", "12개월 정기예금 금리가 3.3%를 넘으면 알려줘"], None


# ------------------------------------------------------------------ follow-up questions about a main-screen proposal (version 3)
def _tail(text: str) -> str:
    """'2,100만 원 말고 1,000만 원만 …' → the part after 말고/대신/아니고 (the value the customer wants instead)."""
    return re.split(r"말고|대신|아니고|아니라", text)[-1]


def detect_proposal_intent(text: str, p: proposals.Proposal) -> str | None:
    """Intent of a question asked while the customer consults the AI about a proposal; None = handle as usual."""
    t = text.replace(" ", "")
    tail = _tail(text)
    if text.strip() == proposals.DETAIL_QUESTION:
        return "proposal_detail"
    if _has(t, "알려", "알림") and _has(t, "오르면", "올라가면", "높아지면", "인상되면", "오를때", "올라가면", "더오르"):
        return "proposal_rate_alert" if p.has_product else None
    if not p.has_product:
        return "proposal_detail" if _has(t, "자세히", "이제안", "왜") else None
    if _has(t, "중간에", "중도해지", "해지하면", "급하게", "급히", "만기전", "깨면") or (_has(t, "돈이필요", "필요하면") and "개월후" not in t):
        return "proposal_early"
    if _has(t, "왜", "추천이유", "추천한이유", "제안한이유", "이유가"):
        return "proposal_why"
    tail_amount, tail_term = parse_krw_amount(tail), parse_term_months(tail)
    if tail_amount and tail_amount != p.amount and _has(t, "이자", "예치", "넣", "맡기", "얼마"):
        return "proposal_amount"
    if tail_term and tail_term != p.term_months and _has(t, "상품", "있어", "어때", "하면", "이면", "로는", "비교", "이자"):
        return "proposal_term"
    if "이자" in t and _has(t, "얼마", "계산"):
        return "proposal_amount"
    if _has(t, "자세히", "이제안", "이상품", "설명"):
        return "proposal_detail"
    return None


def _proposal_head(p: proposals.Proposal) -> str:
    return f"**{p.product_name} · {fmt_krw_short(p.amount)} · {p.term_months}개월**"


def _demo_proposal(ctx: tools.ToolContext, cust: dict, intent: str, text: str, p: proposals.Proposal) -> tuple[str, list]:
    """Template answers for proposal follow-ups. Every number comes from a tool (Python function)."""
    def call(name, args=None):
        return tools.run_tool(ctx, name, args or {})

    follow = [q for q in proposals.follow_up_questions(p) if q.replace(" ", "") != text.replace(" ", "")]
    d, err = call("get_current_proposal")
    if err:
        return d["오류"], []
    if intent == "proposal_detail" or not p.has_product:
        lines = [f"**{p.title}** 제안을 정리해 드릴게요.\n", "**이 제안이 온 이유**", p.reason]
        if p.has_product:
            lines += ["\n**제안 내용**", f"- 상품: {p.product_name}", f"- 금액·기간: {fmt_krw_short(p.amount)} · {p.term_months}개월",
                      f"- 적용금리: 연 {p.applied_rate:.2f}% (기본 {p.base_rate:.2f}% + 우대 {p.bonus:.2f}%p)",
                      f"- 세전 이자 {_won(p.pre_tax_interest)} − 이자소득세 {_won(p.tax)} = **세후 약 {_won(p.after_tax_interest)}**"]
            if p.notes:
                lines += ["\n**유의사항**"] + [f"- {x}" for x in p.notes[:3]]
            lines.append(f"\n{p.basis}. 가입 여부는 고객님께서 직접 결정하시면 됩니다.")
        else:
            lines.append("\n만기 자금으로 들 만한 상품을 추천받거나, 만기일을 다시 확인해 보세요.")
            follow = ["만기 자금으로 들 만한 상품 추천해줘", "만기 예정인 예금 확인해줘"]
        return "\n".join(lines), follow

    if intent == "proposal_why":
        lines = [f"{_proposal_head(p)}을 제안드린 이유예요.\n", "**제안이 생긴 계기**", f"- {p.reason}", "\n**이 상품을 고른 기준**"]
        lines += [f"- {x}" for x in p.reasons] or ["- 가입 가능한 상품 중 예상 적용금리가 가장 높은 상품을 골랐어요."]
        lines.append("\n연구용 규칙 기반 추천이에요 (머신러닝 예측 아님). 금리는 시뮬레이션 값이고, 가입 여부는 고객님께서 직접 결정하시면 됩니다.")
        return "\n".join(lines), follow

    if intent == "proposal_amount":
        amt = parse_krw_amount(_tail(text)) or p.amount
        alt, err = call("calculate_my_interest", {"product_id": p.product_id, "amount": amt, "term_months": p.term_months})
        if err:
            return alt["오류"], follow
        if alt.get("결과"):
            return alt["결과"], follow
        lines = [f"**{p.product_name} · {fmt_krw_short(amt)} · {p.term_months}개월** 기준으로 계산했어요.\n",
                 f"- 적용금리: 연 {alt['적용금리(%)']:.2f}% (기본 {alt['기본금리(%)']:.2f}% + 우대 {alt['우대금리(%p)']:.2f}%p)",
                 f"- 세전 이자 {_won(alt['세전 이자(원)'])} − 이자소득세 {_won(alt['이자소득세(원)'])} = **세후 약 {_won(alt['세후 이자(원)'])}**",
                 f"- 만기 수령액: {_won(alt['만기 수령액(원)'])}"]
        if amt != p.amount:
            base, _ = call("calculate_my_interest", {"product_id": p.product_id, "amount": p.amount, "term_months": p.term_months})
            if not base.get("결과") and "세후 이자(원)" in base:
                lines.append(f"- 같은 기준으로 제안 금액 {fmt_krw_short(p.amount)}을 예치하면 세후 약 {_won(base['세후 이자(원)'])}이에요.")
        if not alt["가입 가능"]:
            lines.append(f"\n이 금액으로는 가입 조건 확인이 필요해요: {alt['비고']}")
        lines.append(f"\n{alt['기준']}. 남는 금액은 입출금 계좌에 그대로 있어요.")
        return "\n".join(lines), follow

    if intent == "proposal_term":
        term = parse_term_months(_tail(text))
        if term not in config.DEPOSIT_TERMS:
            return f"정기예금 기간은 {', '.join(map(str, config.DEPOSIT_TERMS))}개월 중에서 비교할 수 있어요.", follow
        alt, _ = call("calculate_my_interest", {"product_id": p.product_id, "amount": p.amount, "term_months": term})
        cmp, _ = call("compare_deposit_products", {"term_months": term, "amount": p.amount})
        rows = [{"상품": x["상품명"].replace("(가상)", "").strip(), "적용금리": x["예상 적용금리(%)"], "세후 이자": x["세후 예상이자(원)"]}
                for x in cmp.get("비교", []) if x["가입 가능"] == "가능"][:3]
        if alt.get("결과"):
            head = f"{p.product_name}에는 {term}개월 상품이 없어요 (제공 기간: {', '.join(map(str, alt['제공 기간(개월)']))}개월)."
        else:
            head = (f"네, 있어요. **{p.product_name} {term}개월**은 적용금리 연 {alt['적용금리(%)']:.2f}% · "
                    f"{fmt_krw_short(p.amount)} 예치 시 **세후 약 {_won(alt['세후 이자(원)'])}**이에요.")
        lines = [head, f"(제안하신 {p.term_months}개월: 연 {p.applied_rate:.2f}% · 세후 약 {_won(p.after_tax_interest)}, {p.calc_date} 기준)"]
        if rows:
            lines += [f"\n**{term}개월 가입 가능 상품** ({fmt_krw_short(p.amount)} 기준)\n",
                      _table(rows, [("상품", "상품", "text"), ("적용금리", "적용금리", "pct"), ("세후 이자", "세후 이자", "won")])]
        lines.append(f"\n기간이 짧으면 자금을 더 빨리 쓸 수 있고, 이자는 기간과 금리에 따라 달라져요. {cmp.get('기준', '')} · 단리 · 세후 기준.")
        return "\n".join(lines), follow

    if intent == "proposal_early":
        rows = [r for r in d.get("중도해지 시 예시", []) if not r["해지 시점"].startswith("만기")]
        lines = ["정기예금은 만기 전에도 해지할 수 있지만, 약정금리 대신 **중도해지 이율**이 적용돼 이자가 크게 줄어들어요.\n",
                 f"**{p.product_name} {fmt_krw_short(p.amount)} 기준 예시** (가상 상품 가정)"]
        lines += [f"- {r['해지 시점']} 해지: 연 {r['적용 이율(%)']:.2f}% → 세후 {_won(r['세후 이자(원)'])}" for r in rows]
        lines.append(f"- 만기({p.term_months}개월)까지 유지: 연 {p.applied_rate:.2f}% → 세후 {_won(p.after_tax_interest)} (제안 기준)")
        lines += ["\n**미리 대비하는 방법**",
                  "- 곧 쓸 돈이 있다면 그 금액은 빼고 예치하세요. \"6개월 후에 500만 원 쓸 예정이야\"라고 알려 주시면 추천에 반영해요.",
                  "- 기간을 짧게 하거나 나누어 가입하는 방법도 있어요.",
                  f"- 생활비 {config.EMERGENCY_RESERVE_MONTHS}개월분 정도는 입출금 계좌에 남겨 두는 것이 좋아요.",
                  "\n중도해지 이율은 기본금리를 기준으로 한 가상 상품 가정이에요."]
        return "\n".join(lines), follow

    if intent == "proposal_rate_alert":
        cur = simulation.product_rate(p.product_id, p.term_months)
        th = parse_rate(text)
        th = float(th) if th is not None else round((cur or p.base_rate) + config.BETTER_PRODUCT_MIN_IMPROVEMENT, 2)
        r, err = call("create_rate_alert", {"threshold": th, "term_months": p.term_months, "product_id": p.product_id})
        if err:
            return r["오류"], follow
        if r["결과"].startswith("등록하지 않음"):
            return (f"{p.product_name} {p.term_months}개월 기본금리가 이미 연 {r['현재 최고 기본금리(%)']:.2f}%로 기준 이상이에요. "
                    "더 높은 기준을 말씀해 주세요 (예: \"3.5%가 넘으면 알려줘\")."), follow
        return (f"{r['결과']}.\n\n- 조건: **{r['조건']}**\n- 현재 {p.product_name} {p.term_months}개월 기본금리: 연 {cur:.2f}%\n\n"
                f"기본금리가 연 {th:.2f}% 이상이 되면 알림함과 AI 비서 메인 화면으로 알려드릴게요. "
                "기준을 바꾸려면 \"3.5%가 넘으면 알려줘\"처럼 말씀해 주세요. 가상 금리 시뮬레이션을 주 단위로 확인하며, 실시간 모니터링이 아니에요."), \
            [q for q in follow if "금리가 더 오르면" not in q] + ["내 알림 설정 보여줘"]
    return "", follow


def _llm_follow_ups(intents: list[str]) -> list[str]:
    if "rate_alert" in intents or "maturity_alert" in intents or "better_alert" in intents:
        return ["내 알림 설정 보여줘", "나에게 맞는 정기예금 추천해줘"]
    if "recommend" in intents or "preference" in intents:
        return ["24개월로 하면 어떻게 돼?", "중도해지하면 어떻게 돼?", "더 적합한 예금상품이 나오면 알려줘"]
    return ["나에게 맞는 정기예금 추천해줘", "내 여유자금으로 가입할 수 있는 상품을 찾아줘"]


# ------------------------------------------------------------------ main entry
def handle_message(customer_id: str, text: str, history: list[dict], provider: LLMProvider, pending: dict | None = None,
                   proposal_id: int | None = None) -> AssistantReply:
    """proposal_id: the main-screen proposal the customer is consulting about (its facts become the chat context)."""
    cust = customer_analysis.get_customer(customer_id)
    proposal = proposals.get(proposal_id, customer_id) if proposal_id else None
    ctx = tools.ToolContext("customer", customer_id=customer_id, actor=customer_id, provider=provider, request_text=text,
                            proposal=proposal)
    llm_error = None
    if proposal and text.strip() != proposals.DETAIL_QUESTION:   # follow-up question about a proposal (engagement event)
        responses.record(customer_id, "chat_followup", proposal.notification_id, text[:200], surface="chat")

    sp = system_prompt(cust) + (proposals.context_prompt(proposal) if proposal else "")
    resp = run_agent(provider, sp, history, text, ctx)
    if resp is not None and not resp.error:
        intents = [TOOL_INTENT.get(t["tool"], "llm") for t in ctx.trace]
        intent = intents[0] if intents else "general"
        follow = [q for q in proposals.follow_up_questions(proposal) if q != text] if proposal else _llm_follow_ups(intents)
        reply = AssistantReply(resp.text, resp, intent, ctx.actions, follow, None, ctx.trace)
    else:
        if resp is not None:
            llm_error = fallback_note(provider, resp)
            ctx.trace.clear()
            ctx.actions.clear()
        pintent = detect_proposal_intent(text, proposal) if proposal else None
        if pintent:
            intent, new_pending = pintent, None
            md, follow = _demo_proposal(ctx, cust, pintent, text, proposal)
        else:
            intent = detect_intent(text, pending)
            md, follow, new_pending = _demo(ctx, cust, intent, text, pending)
            if proposal:
                follow = (follow[:2] + [q for q in proposals.follow_up_questions(proposal) if q not in follow])[:5]
        if not md:  # general question: pre-written FAQ only
            d = DemoProvider().generate([{"role": "user", "content": text}])
            md = d.text
        resp = LLMResponse(md, "demo", "template", True, error=llm_error)
        reply = AssistantReply(md, resp, intent, ctx.actions, follow, new_pending, ctx.trace)
    _log(customer_id, "user", text, None, reply.intent)
    _log(customer_id, "assistant", reply.text, reply.response, reply.intent)
    return reply


def _log(customer_id: str, role: str, content: str, resp: LLMResponse | None, intent: str) -> int:
    return database.execute(
        "INSERT INTO chat_messages (channel, session_key, customer_id, role, content, provider, model, is_demo, intent, created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        ("customer", customer_id, customer_id, role, content, resp.provider if resp else None, resp.model if resp else None,
         int(resp.is_demo) if resp else None, intent, database.now_str()),
    )


def welcome_suggestions(customer_id: str) -> list[str]:
    """Personalised starter questions (like the suggestion chips in the reference app)."""
    fs = customer_analysis.financial_summary(customer_id, simulation.sim_date())
    s = []
    if fs["maturing_deposits"] and fs["maturing_deposits"][0]["days_to_maturity"] <= 60:
        s += ["만기 예정인 예금 확인해줘", "내 정기예금이 만기되기 일주일 전에 알려줘"]
    if fs["idle_funds"] >= config.MIN_IDLE_FUNDS_FOR_OFFER:
        s.append("내 여유자금으로 가입할 수 있는 상품을 찾아줘")
    s += ["나에게 맞는 정기예금 추천해줘", "12개월 정기예금 금리가 3.3%를 넘으면 알려줘", "나에게 더 적합한 예금상품이 나오면 알려줘"]
    if not preferences.get(customer_id)["has_saved"]:
        s.append("정기예금 중도해지하면 어떻게 돼?")
    return s[:5]
