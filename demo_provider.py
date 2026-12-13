"""Demo provider used when no API key is configured.

It never calls a model. It returns short PRE-WRITTEN answers for a few general questions and
otherwise explains that an LLM connection is needed. All responses are labelled is_demo=True.
"""
from __future__ import annotations

from services.llm.base import LLMProvider, LLMResponse

DEMO_FAQ = [
    (("중도해지", "중도 해지"), "정기예금을 만기 전에 해지하면 일반적으로 약정 금리보다 낮은 중도해지 금리가 적용됩니다. 구체적인 중도해지 이율은 상품설명서에서 확인해야 합니다."),
    (("세금", "이자소득세", "세후"), "예금 이자에는 일반적으로 이자소득세 15.4%(소득세 14% + 지방소득세 1.4%)가 원천징수됩니다. 본 프로토타입의 세후 이자 계산도 15.4%를 적용합니다."),
    (("예금자보호", "예금자 보호"), "예금자보호제도는 금융회사가 예금을 지급할 수 없을 때 일정 한도까지 예금을 보호하는 제도입니다. 보호 한도와 대상은 예금보험공사 안내를 확인해 주세요."),
    (("단리", "복리"), "단리는 원금에만 이자가 붙고, 복리는 이자에도 다시 이자가 붙는 방식입니다. 정기예금은 단리 상품이 많으며, 이 프로토타입의 이자 계산기는 단리와 월복리를 모두 지원합니다."),
    (("정기예금이", "정기예금 이란", "정기예금이란"), "정기예금은 일정 금액을 정해진 기간 동안 예치하고 만기에 원금과 약정 이자를 받는 상품입니다."),
]

GENERAL_FALLBACK = (
    "현재 **데모 모드**(LLM 미연결)라 자유 질문에는 답변을 생성하지 않아요.\n\n"
    "데모 모드에서도 다음 요청은 가상 데이터로 동작해요.\n"
    "- 내 금융현황·여유자금·지출 패턴 분석\n- 맞춤 정기예금 추천 (\"24개월로 하면?\" 같은 기간 변경 포함)\n"
    "- 상품 비교 · 가입 가능 상품 찾기 · 이자 계산 · 중도해지 안내\n"
    "- 알림 요청: \"12개월 정기예금 금리가 3.3%를 넘으면 알려줘\", \"내 정기예금이 만기되기 일주일 전에 알려줘\", "
    "\"나에게 더 적합한 예금상품이 나오면 알려줘\"\n"
    "- 선호 기간·지출 계획 저장: \"6개월 후에 1,000만 원 쓸 예정이야\"\n\n"
    "LLM 응답을 사용하려면 README의 'API Key 설정' 절차에 따라 키를 등록하세요."
)


class DemoProvider(LLMProvider):
    key = "demo"
    label = "데모 모드 (LLM 미연결)"
    is_live = False

    def __init__(self):
        super().__init__("template")

    def generate(self, messages: list[dict], system: str | None = None, max_tokens: int = 2000) -> LLMResponse:
        last = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        for keys, answer in DEMO_FAQ:
            if any(k in last for k in keys):
                return LLMResponse(answer, self.key, self.model, True)
        return LLMResponse(GENERAL_FALLBACK, self.key, self.model, True)
