"""Staff AI work assistant for the personal-deposit desk (KB GenAI 고도화 시연).

Natural-language requests such as
    "정기예금을 추천할 만한 고객을 찾아줘" / "여유자금이 1,000만 원 이상인 고객을 보여줘" /
    "다음 달에 정기예금 만기가 도래하는 고객을 찾아줘" / "김하늘 고객에게 적합한 예금상품을 추천해 줘" /
    "해당 고객에게 보낼 맞춤형 메시지를 작성해 줘"
are answered by calling real functions (services/tools.py). With an LLM key the model chooses the tools;
without one a rule-based router does. A nudge is only ever saved as a draft: it reaches the customer's app
after a staff member approves it in the review menu, and nothing is sent outside the prototype.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from core import config, database
from core.utils import fmt_krw_short, parse_krw_amount, parse_rate, parse_term_months
from services import simulation, tools
from services.llm.agent import fallback_note, run_agent
from services.llm.base import LLMProvider, LLMResponse

EXAMPLES = [
    "정기예금을 추천할 만한 고객을 찾아줘",
    "여유자금이 1,000만 원 이상인 고객을 보여줘",
    "다음 달에 정기예금 만기가 도래하는 고객을 찾아줘",
    "김하늘 고객에게 적합한 예금상품을 추천해 줘",
    "해당 고객에게 보낼 맞춤형 메시지를 작성해 줘",
]


def system_prompt(memory: dict) -> str:
    last = f"{memory.get('last_customer_name')}({memory.get('last_customer_id')})" if memory.get("last_customer_id") else "없음"
    return f"""당신은 KAIST Finance MBA 연구용 프로토타입의 'KB GenAI 고도화 · 개인예금 AI 업무 어시스턴트'입니다. 실제 KB국민은행 시스템이 아닙니다.
은행 직원의 정기예금 고객 분석·대상 선정·상품 추천·넛지 초안 작성을 돕습니다.
가상 기준일: {simulation.sim_date().isoformat()} (시뮬레이션 {simulation.get_sim_state()['step']}주차). 직전 대화의 고객: {last}.

원칙
- 고객·잔액·여유자금·만기·금리·이자·추천·대상 선정은 반드시 도구로 확인하고 도구 결과에 있는 수치만 사용하세요. 추정하거나 지어내지 마세요.
- '관심도 점수'는 규칙 기반 우선순위 점수입니다. 가입확률이나 넛지 효과(인과효과)가 아니라는 점을 혼동하지 마세요.
- "해당 고객", "이 고객"은 직전 대화의 고객입니다. 고객을 지정하지 않고 도구를 호출하면 그 고객이 사용됩니다.
- 승인된 넛지의 진행(고객 화면 표시·열람·상품 조회·AI 상담·가입 의향·거절)은 get_nudge_status로 확인하세요. 시연 기록이며 실제 마케팅 성과나 실제 가입이 아닙니다.
- 메시지·넛지 요청은 draft_nudge로 '검토 대기' 초안만 저장합니다. 승인·발송은 하지 않습니다. 직원이 '넛지 검토·승인' 메뉴에서 승인해야 해당 고객의 앱에만 표시되며 외부 발송은 없습니다.
- 마케팅 수신 미동의 또는 맞춤 제안 수신 해제 고객은 넛지 대상이 아닙니다. 도구가 거절하면 그 이유를 설명하세요.
- 고객 목록은 마크다운 표로 핵심만(최대 10명) 보여 주고, 다음에 할 수 있는 업무를 한 줄로 제안하세요.
- 한국어 업무용 문체로 간결하게 답하세요. 모든 데이터는 가상 데이터입니다."""


@dataclass
class StaffReply:
    text: str
    response: LLMResponse
    intent: str
    trace: list = field(default_factory=list)
    follow_ups: list = field(default_factory=list)


def _names() -> list[str]:
    return [r["name"] for r in database.query_all("SELECT DISTINCT name FROM customers")]


def find_customer_ref(text: str) -> dict:
    m = re.search(r"\bC\d{4}\b", text.upper())
    if m:
        return {"customer_id": m.group(0)}
    hits = sorted((n for n in _names() if n in text), key=len, reverse=True)
    return {"name": hits[0]} if hits else {}


def detect_intent(text: str) -> str:
    t = text.replace(" ", "")
    ref = find_customer_ref(text)
    pronoun = any(w in t for w in ("해당고객", "이고객", "그고객", "이분", "그분"))
    if any(w in t for w in ("메시지", "넛지", "문자", "안내문", "알림문")) and any(w in t for w in ("작성", "만들", "써", "초안", "생성")):
        return "draft"
    if any(w in t for w in ("검토대기", "승인대기", "대기중인넛지", "승인할", "검토할")):
        return "pending"
    if any(w in t for w in ("넛지", "제안", "메시지")) and any(w in t for w in ("반응", "진행", "상태", "열람", "봤", "확인했", "결과")):
        return "nudge_status"
    if "여유자금" in t and parse_krw_amount(text) and not ref:
        return "search_idle"
    if "만기" in t and any(w in t for w in ("고객", "찾아", "보여", "목록", "누구")) and not ref:
        return "search_maturity"
    if any(w in t for w in ("추천할만한고객", "대상고객", "넛지대상", "추천대상", "타깃", "타겟", "제안할고객", "권유할고객")):
        return "targets"
    if (ref or pronoun) and any(w in t for w in ("추천", "적합한", "맞는상품", "어떤상품")):
        return "recommend"
    if "이자" in t and parse_krw_amount(text):
        return "interest"
    if "비교" in t:
        return "compare"
    if (ref or pronoun) and any(w in t for w in ("분석", "정보", "현황", "보여", "알려", "조회", "어때", "상황")):
        return "profile"
    if "상품" in t and any(w in t for w in ("검색", "목록", "금리", "찾아", "보여")):
        return "products"
    if "고객" in t and any(w in t for w in ("찾아", "보여", "검색", "목록")):
        return "targets"
    return "help"


def _won(x) -> str:
    return f"{int(x):,}원" if x is not None else "-"


def _compact(rows: list[dict]) -> list[dict]:
    """Shorter cells for the chat pane: money in 만원, one '넛지' column with the block reason."""
    out = []
    for r in rows:
        r = dict(r)
        if "여유자금(원)" in r:
            r["여유자금"] = fmt_krw_short(r["여유자금(원)"])
        if "넛지 가능" in r:
            reason = r.get("제한 사유")
            r["넛지"] = "가능" if r["넛지 가능"] else f"불가 · {reason}" if reason and reason != "-" else "불가"
        out.append(r)
    return out


def _rows_table(rows: list[dict], cols: list[str]) -> str:
    def fmt(k, v):
        if v is None:
            return "-"
        if isinstance(v, bool):
            if k == "넛지 가능":
                return "가능" if v else "불가"
            return "동의" if v else "미동의"
        if isinstance(v, (int, float)) and "원" in k:
            return f"{int(v):,}"
        return str(v)
    return "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join(
        "| " + " | ".join(fmt(c, r.get(c)) for c in cols) + " |" for r in rows)


def _demo(ctx: tools.ToolContext, intent: str, text: str) -> tuple[str, list]:
    ref = find_customer_ref(text)
    term = parse_term_months(text)
    term = term if term in config.DEPOSIT_TERMS else None
    amount = parse_krw_amount(text)

    def call(name, args=None):
        return tools.run_tool(ctx, name, args or {})

    if intent == "targets":
        r, _ = call("find_deposit_targets", {"limit": 10})
        blocked = ", ".join(f"{k} {v}명" for k, v in r["제한 사유별 고객 수"].items()) or "없음"
        return (f"정기예금 넛지 대상 후보입니다 (기준일 {r['기준일']}).\n\n- 추천 계기(여유자금·만기·목돈 유입)가 있는 고객 **{r['신호 보유 고객 수']}명** 중 "
                f"넛지 가능 **{r['넛지 가능 고객 수']}명** · 제한: {blocked}\n\n"
                + _rows_table(r["상위 고객"], ["고객번호", "이름", "나이", "관심도 점수", "신호"])
                + f"\n\n{r['점수 설명']}", ["첫 번째 고객 분석해줘" if not r["상위 고객"] else f"{r['상위 고객'][0]['이름']} 고객 분석해줘",
                                        "여유자금이 1,000만 원 이상인 고객을 보여줘"])
    if intent == "search_idle":
        r, _ = call("search_customers", {"min_idle_funds": amount, "limit": 10, "sort_by": "idle_funds"})
        return (f"**{' · '.join(r['조건'])}** 고객 **{r['해당 고객 수']}명** (상위 10명, 여유자금 순, 기준일 {r['기준일']})\n\n"
                + _rows_table(_compact(r["고객 목록"]), ["고객번호", "이름", "나이", "여유자금", "유지(개월)", "넛지"])
                + "\n\n여유자금 = 입출금 잔액 − 월평균 지출 × 3개월 (연구용 가정). 마케팅 미동의 고객은 넛지 대상에서 제외됩니다.",
                ["정기예금을 추천할 만한 고객을 찾아줘", "다음 달에 정기예금 만기가 도래하는 고객을 찾아줘"])
    if intent == "search_maturity":
        t = text.replace(" ", "")
        args = {"limit": 10, "sort_by": "maturity"}
        m = re.search(r"(\d+)\s*일", text)
        if "이번달" in t:
            args["maturity_month"] = "this_month"
        elif m:
            args["maturity_within_days"] = int(m.group(1))
        else:
            args["maturity_month"] = "next_month"
        r, _ = call("search_customers", args)
        return (f"**{' · '.join(r['조건'])}** 고객 **{r['해당 고객 수']}명** (가상 기준일 {r['기준일']})\n\n"
                + _rows_table(_compact(r["고객 목록"]), ["고객번호", "이름", "나이", "만기 예금", "넛지"])
                + "\n\n만기 30일 이내 고객은 매주 가상 시뮬레이션에서 재예치 안내 초안이 자동으로 만들어지며, 직원 승인 후에만 고객에게 표시됩니다.",
                [f"{r['고객 목록'][0]['이름']} 고객에게 적합한 예금상품을 추천해 줘" if r["고객 목록"] else "정기예금을 추천할 만한 고객을 찾아줘"])
    if intent == "profile":
        r, err = call("get_customer_profile", ref)
        if err:
            return r["오류"], []
        b, s = r["기본정보"], r["금융 요약"]
        deps = "\n".join(f"  - {d['상품명']} {_won(d['잔액(원)'])} · 만기 {d['만기일']} ({d['상태']})" for d in r["정기예금"]) or "  - 없음"
        needs = "\n".join(f"  - {n['need']}: {n['detail']}" for n in r["금융 니즈"])
        return (f"**{b['이름']}** ({b['고객번호']} · {b['나이']}세 · {b['직업']} · {b['등급']}) · 마케팅 수신 {'동의' if b['마케팅 수신 동의'] else '**미동의**'}\n\n"
                f"- 입출금 {fmt_krw_short(s['입출금 잔액(원)'])} · 정기예금 {fmt_krw_short(s['정기예금 잔액(원)'])} · 대출 {fmt_krw_short(s['대출 잔액(원)'])}\n"
                f"- 월평균 입금 {fmt_krw_short(s['월평균 입금(원)'])} / 지출 {fmt_krw_short(s['월평균 지출(원)'])} · 저축률 {s['월 저축률(%)']:.0f}%\n"
                f"- 여유자금 추정 **{fmt_krw_short(s['여유자금 추정(원)'])}** · {s['여유자금 연속 유지(개월)']}개월 연속 유지\n"
                f"- 정기예금\n{deps}\n- 금융 니즈\n{needs}\n"
                f"- 고객 설정: {r['고객 설정']['예정 지출']}\n"
                f"- 관심도 점수 {r['관심도 점수(규칙 기반, 확률 아님)']:.1f} (규칙 기반 · 확률 아님) · 넛지 {'가능' if r['넛지 가능 여부'] else '불가 — ' + r['제한 사유']}",
                [f"{b['이름']} 고객에게 적합한 예금상품을 추천해 줘", "해당 고객에게 보낼 맞춤형 메시지를 작성해 줘"])
    if intent == "recommend":
        r, err = call("recommend_deposit", {**ref, "term_months": term, "amount": amount})
        if err:
            return r["오류"], []
        if not r["추천 가능"]:
            return f"{r['고객']} 고객은 현재 추천이 어렵습니다: " + " / ".join(r["사유"]), []
        et = "\n".join(f"| {x['해지 시점']} | {x['적용 이율(%)']:.2f}% | {_won(x['세후 이자(원)'])} |" for x in r["중도해지 시 예시"])
        return (f"**{r['고객']} 고객 추천 — {r['상품명']} {r['기간(개월)']}개월**\n\n"
                f"| 항목 | 값 |\n|---|---|\n| 추천 계기 | {r['추천 계기']} |\n| 예치 제안 금액 | {_won(r['예치 제안 금액(원)'])} |\n"
                f"| 적용금리 | 연 {r['예상 적용금리(%)']:.2f}% (기본 {r['기본금리(%)']:.2f}% + 우대 {r['우대금리(%p)']:.2f}%p) |\n"
                f"| 세전 이자 | {_won(r['세전 이자(원)'])} |\n| 이자소득세(15.4%) | {_won(r['이자소득세(원)'])} |\n| 세후 이자 | **{_won(r['세후 이자(원)'])}** |\n\n"
                "**추천 이유**\n" + "\n".join(f"- {x}" for x in r["추천 이유"]) +
                "\n\n**유동성·중도해지 유의사항**\n" + "\n".join(f"- {x}" for x in r["유의사항"]) +
                f"\n\n| 해지 시점 | 적용 이율 | 세후 이자 |\n|---|---|---|\n{et}\n\n금리는 {r['기준 금리 시점']} 기준 · 중도해지 이율은 가상 상품 가정입니다.",
                ["해당 고객에게 보낼 맞춤형 메시지를 작성해 줘", "24개월로 다시 추천해 줘"])
    if intent == "draft":
        tone = "benefit" if "혜택" in text else ("brief" if "짧" in text or "간결" in text else "info")
        r, err = call("draft_nudge", {**ref, "tone": tone, "term_months": term})
        if err:
            return r["오류"], ["정기예금을 추천할 만한 고객을 찾아줘"]
        checks = "\n".join(f"- {c}" for c in r.get("점검 결과", []))
        return (f"{r['결과']}\n\n- 고객: **{r['고객']}** · 넛지 ID {r['nudge_id']} · 상태: {r['상태']}\n"
                + (f"- 상품: {r['상품']} {r['기간(개월)']}개월 · {_won(r['금액(원)'])} · 연 {r['예상 적용금리(%)']:.2f}% · 계기: {r['넛지 계기']}\n" if "상품" in r else "")
                + "\n> " + r["메시지"].replace("\n", "\n> ") + (f"\n\n**자동 점검**\n{checks}" if checks else "")
                + "\n\n'넛지 검토·승인' 메뉴에서 문구를 수정·승인하거나 반려할 수 있습니다.", ["검토 대기 중인 넛지 보여줘"])
    if intent == "pending":
        r, _ = call("list_pending_nudges", ref)
        if not r["목록"]:
            return "검토 대기 중인 넛지가 없습니다.", ["정기예금을 추천할 만한 고객을 찾아줘"]
        return (f"검토 대기 넛지 **{r['검토 대기 건수']}건** (최근 20건)\n\n" + _rows_table(r["목록"], ["nudge_id", "고객", "계기", "상품", "금액(원)", "생성일(가상)"])
                + "\n\n승인은 '넛지 검토·승인' 메뉴에서 직원이 직접 합니다.", [])
    if intent == "nudge_status":
        r, err = call("get_nudge_status", ref)
        if err:
            return r["오류"], ["정기예금을 추천할 만한 고객을 찾아줘"]
        if not r["넛지"]:
            return f"{r['고객']} 고객에게 작성된 넛지가 없습니다.", ["해당 고객에게 보낼 맞춤형 메시지를 작성해 줘"]
        rows = [{"ID": x["nudge_id"], "유형": x["넛지 유형"], "상품": x["상품"].replace("(가상)", "").strip(), "현재 단계": x["현재 단계"],
                 "고객 반응": " → ".join(s for s in x["완료 단계"] if s not in ("검토 대기", "승인")) or "아직 없음"} for x in r["넛지"]]
        return (f"**{r['고객']} 고객 넛지 진행 상태**\n\n" + _rows_table(rows, ["ID", "유형", "상품", "현재 단계", "고객 반응"])
                + f"\n\n{r['안내']} 단계별 날짜는 '넛지 검토·승인' 메뉴에서 확인할 수 있습니다."), []
    if intent == "compare":
        r, err = call("compare_products", {**ref, "term_months": term, "amount": amount})
        if err:
            return r["오류"], []
        if "고객" in r:
            cols = ["상품명", "기본금리(%)", "적용 가능 우대(%p)", "예상 적용금리(%)", "세후 예상이자(원)", "가입 가능"]
            return f"**{r['고객']} 고객 · {r['기간(개월)']}개월 · {_won(r['기준 금액(원)'])}** 기준 ({r['기준']})\n\n" + _rows_table(r["비교"], cols), []
        rows = [{"상품명": x["product_name"], "기본금리(%)": x["base_rate"], "최고금리(%)": x["max_rate"], "가입 대상": x["join_member"],
                 "최소 가입금액(원)": x["min_amount"]} for x in r["비교"]]
        return (f"**{r['기간(개월)']}개월 상품 금리** ({r['기준']}, 가상 상품)\n\n" + _rows_table(rows, list(rows[0]) if rows else ["상품명"])
                + "\n\n고객을 지정하면 그 고객의 가입 가능 여부와 예상 적용금리를 계산합니다."), []
    if intent == "products":
        r, _ = call("search_products", {"term_months": term})
        rows = [{"상품명": x["product_name"], "기간(개월)": x["term_months"], "기본금리(%)": x["base_rate"], "최고금리(%)": x["max_rate"],
                 "가입 대상": x["join_member"]} for x in r["검색 결과"][:20]]
        return f"가상 정기예금 상품 ({r['기준']})\n\n" + _rows_table(rows, list(rows[0]) if rows else ["상품명"]), []
    if intent == "interest":
        rate = parse_rate(text)
        r, err = call("calculate_interest", {"amount": amount, "term_months": term or 12, "rate": rate})
        if err:
            return r["오류"], []
        return (f"{_won(r['예치금액(원)'])} · {r['기간(개월)']}개월 · 연 {r['연 금리(%)']:.2f}% ({r['계산 방식']})\n\n"
                f"세전 {_won(r['세전 이자(원)'])} − 세금 {_won(r['이자소득세 15.4%(원)'])} = **세후 {_won(r['세후 이자(원)'])}** · 만기 수령액 {_won(r['만기 수령액(원)'])}"), []
    return ("데모 모드(LLM 미연결)에서는 다음 업무 요청을 처리할 수 있습니다.\n\n" + "\n".join(f"- {e}" for e in EXAMPLES) +
            "\n- 김하늘 고객 분석해줘 · 검토 대기 중인 넛지 보여줘 · 김하늘 고객 넛지 반응 어때? · 12개월 상품 금리 비교해줘\n\n"
            "LLM을 연결하면 자유로운 표현도 이해해 같은 업무 기능을 호출합니다."), EXAMPLES[:3]


def handle(text: str, history: list[dict], provider: LLMProvider, memory: dict, actor: str = "직원") -> StaffReply:
    """memory is the caller's dict (session state); the last customer discussed is kept there."""
    ctx = tools.ToolContext("staff", actor=actor, provider=provider, memory=memory, request_text=text)
    ref = find_customer_ref(text)
    if ref:  # remember an explicitly named customer even before a tool runs
        try:
            tools.resolve_customer(ctx, ref)
        except tools.ToolError:
            pass
    resp = run_agent(provider, system_prompt(memory), history, text, ctx)
    if resp is not None and not resp.error:
        intent = ctx.trace[0]["tool"] if ctx.trace else "general"
        reply = StaffReply(resp.text, resp, intent, ctx.trace, [])
    else:
        err = fallback_note(provider, resp)
        ctx.trace.clear()
        intent = detect_intent(text)
        md, follow = _demo(ctx, intent, text)
        reply = StaffReply(md, LLMResponse(md, "demo", "template", True, error=err), intent, ctx.trace, follow)
    for role, content, r in (("user", text, None), ("assistant", reply.text, reply.response)):
        database.execute(
            "INSERT INTO chat_messages (channel, session_key, customer_id, role, content, provider, model, is_demo, intent, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("staff:deposit_assistant", actor, memory.get("last_customer_id"), role, content, r.provider if r else None,
             r.model if r else None, int(r.is_demo) if r else None, reply.intent, database.now_str()))
    return reply
