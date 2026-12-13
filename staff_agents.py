"""Staff-side AI agents (reproduction of the KB GenAI menu structure).

The menu structure follows the hand-drawn sketch based on a staff member's description. The detailed
behaviour of the real KB GenAI agents is NOT confirmed; the prompts below are the research team's own.
"""
from __future__ import annotations

import json

from core import database
from services import customer_analysis, simulation
from services.llm.base import LLMProvider, LLMResponse
from services.llm.factory import generate_with_fallback

COMMON_RULES = (
    "당신은 KAIST 연구용 프로토타입의 은행 직원용 AI 업무지원 에이전트입니다. 실제 KB국민은행 시스템이 아닙니다. "
    "제공된 고객 정보는 가상 데이터입니다. 확인되지 않은 사실은 추정이라고 밝히고, 최종 판단과 결재는 직원이 한다는 전제로 "
    "검토용 초안을 작성하세요. 한국어로 간결하게 답하세요."
)

AGENTS: dict[str, dict] = {
    "general": {
        "name": "일반 AI 채팅", "group": "공통", "basis": "AS-IS 구조 재현",
        "description": "업무 관련 일반 질의응답 (사내 규정·상품 문의 등)",
        "system": COMMON_RULES,
        "quick": ["정기예금 중도해지 이율 안내 문구 초안 작성해줘", "고객 응대 시 금리 변동 위험 설명 예시 알려줘"],
    },
    "pb_wm": {
        "name": "PB / WM", "group": "영업점", "basis": "AS-IS 구조 재현 (세부 기능 미확인)",
        "description": "자산관리 고객 상담 준비 · 포트폴리오 요약",
        "system": COMMON_RULES + " 역할: PB/WM 상담 준비. 고객 자산 구성 요약, 상담 포인트, 적합성 유의사항을 정리합니다.",
        "quick": ["선택 고객의 자산 구성과 상담 포인트를 정리해줘", "안정형 고객 상담 시 유의사항 정리해줘"],
    },
    "personal_loan": {
        "name": "개인대출", "group": "영업점", "basis": "AS-IS 구조 재현 (세부 기능 미확인)",
        "description": "개인대출 상담 · 상환능력 검토 보조",
        "system": COMMON_RULES + " 역할: 개인대출 상담 보조. 소득·지출·기존 대출로 상환 여력을 요약하되 승인 여부를 단정하지 않습니다.",
        "quick": ["선택 고객의 소득 대비 지출과 대출 현황을 요약해줘", "DSR 개념을 고객에게 쉽게 설명하는 문구 써줘"],
    },
    "personal_deposit": {
        "name": "개인예금", "group": "영업점", "basis": "AS-IS 구조 재현 + 연구진 추가 분석 연계",
        "description": "수신 상품 상담 · 만기 관리 (연구진 추가 기능과 연계)",
        "system": COMMON_RULES + " 역할: 개인 수신 상담. 고객의 만기 일정, 여유자금, 적합한 정기예금 비교 포인트를 정리합니다.",
        "quick": ["선택 고객의 만기 일정과 재예치 상담 포인트 정리해줘", "정기예금 상품 비교 설명 스크립트 작성해줘"],
    },
    "corporate_loan": {
        "name": "기업대출", "group": "영업점", "basis": "AS-IS 구조 재현 (현업 설명 기반 손그림)",
        "description": "기업대출 심사보고서 작성 보조 (현업 설명 기반 워크플로)",
        "system": COMMON_RULES + " 역할: 기업여신 심사의견서 초안 작성 보조. 재무·신용·위험 정보를 항목별로 정리하고, 확인 필요 사항을 명시합니다.",
        "quick": ["기업대출 심사의견서 목차 초안 만들어줘", "부도예측률·신용등급을 심사의견에 반영하는 문장 예시 써줘"],
        "workflow": [
            "고객 식별 — 기업 대상 확인 (서류 스캔 등으로 고객번호를 찾는 방식으로 설명됨)",
            "기존 전산화면에서 대출·예금·거래정보 조회",
            "부도예측률, 신용등급 등 위험정보 사전 파악",
            "심사보고서(심사의견서) 작성 및 추가서류 업로드",
            "직원 최종 확인 후 결재 상신",
        ],
    },
    "risk": {
        "name": "리스크", "group": "본부", "basis": "AS-IS 구조 재현 (세부 기능 미확인)",
        "description": "리스크 관리 보고·모니터링 보조",
        "system": COMMON_RULES + " 역할: 본부 리스크 관리 보조. 금리 변화가 수신 포트폴리오에 미치는 영향을 정성적으로 정리합니다.",
        "quick": ["금리 상승 시 정기예금 이동 리스크 점검 항목 정리해줘"],
    },
    "esg": {
        "name": "ESG", "group": "본부", "basis": "AS-IS 구조 재현 (세부 기능 미확인)",
        "description": "ESG 보고서·공시 작성 보조",
        "system": COMMON_RULES + " 역할: ESG 업무 보조. 공시 문서 초안, 지표 정의를 정리합니다.",
        "quick": ["금융회사 ESG 보고서 목차 예시 만들어줘"],
    },
}


def customer_context(customer_id: str | None) -> dict | None:
    if not customer_id:
        return None
    cust = customer_analysis.get_customer(customer_id)
    fs = customer_analysis.financial_summary(customer_id, simulation.sim_date())
    return {
        "고객": {k: cust[k] for k in ("customer_id", "name", "age", "occupation", "segment", "risk_profile", "marketing_consent")},
        "자산": {k: round(fs[k]) for k in ("demand_balance", "deposit_balance", "savings_balance", "loan_balance", "net_assets",
                                          "avg_inflow", "avg_outflow", "idle_funds")},
        "만기예정": [{k: d[k] for k in ("product_name", "balance", "maturity_date", "days_to_maturity")} for d in fs["maturing_deposits"][:3]],
        "비고": "시연용 가상 데이터",
    }


def demo_answer(agent_key: str, question: str, ctx: dict | None) -> str:
    a = AGENTS[agent_key]
    lines = [f"**[{a['name']} 에이전트 · 데모 응답]**", "",
             "현재 LLM이 연결되지 않아 사전 작성된 안내만 표시합니다. API Key를 설정하면 아래 질문에 대해 LLM이 초안을 작성합니다.", "",
             f"- 질문: {question}"]
    if ctx:
        c, s = ctx["고객"], ctx["자산"]
        lines += ["", "**선택 고객 요약 (가상 데이터, 시스템 계산값)**",
                  f"- {c['name']} ({c['age']}세, {c['occupation']}, {c['segment']}, 투자성향 {c['risk_profile']})",
                  f"- 입출금 {s['demand_balance']:,}원 · 정기예금 {s['deposit_balance']:,}원 · 대출 {s['loan_balance']:,}원",
                  f"- 월평균 입금 {s['avg_inflow']:,}원 / 지출 {s['avg_outflow']:,}원 · 여유자금(가정 기반) {s['idle_funds']:,}원"]
        for d in ctx["만기예정"]:
            lines.append(f"- 만기 예정: {d['product_name']} {d['balance']:,}원 ({d['maturity_date']}, D-{d['days_to_maturity']})")
    if a.get("workflow"):
        lines += ["", "**현업 설명 기반 업무 흐름 (재구성)**"] + [f"{i}. {w}" for i, w in enumerate(a["workflow"], 1)]
    return "\n".join(lines)


def ask_agent(agent_key: str, question: str, history: list[dict], provider: LLMProvider, customer_id: str | None = None) -> LLMResponse:
    a = AGENTS[agent_key]
    ctx = customer_context(customer_id)
    content = question if not ctx else f"[선택 고객 정보 — 가상 데이터]\n{json.dumps(ctx, ensure_ascii=False)}\n\n[직원 질문]\n{question}"
    msgs = [{"role": m["role"], "content": m["content"]} for m in history[-6:]] + [{"role": "user", "content": content}]
    resp = generate_with_fallback(provider, msgs, a["system"], demo_answer(agent_key, question, ctx), max_tokens=2000)
    for role, text, r in (("user", question, None), ("assistant", resp.text, resp)):
        database.execute(
            "INSERT INTO chat_messages (channel, session_key, customer_id, role, content, provider, model, is_demo, intent, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("staff", agent_key, customer_id, role, text, r.provider if r else None, r.model if r else None,
             int(r.is_demo) if r else None, agent_key, database.now_str()),
        )
    return resp
