"""Provider-neutral LLM interface.

Every provider returns an LLMResponse that records whether the text is a real LLM answer or a
pre-written demo response, so the UI can label it clearly.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    provider: str          # e.g. "anthropic", "openai", "local", "demo"
    model: str
    is_demo: bool          # True = pre-written template / rule-based text, not an LLM output
    error: str | None = None

    @property
    def source_label(self) -> str:
        if self.is_demo:
            return "데모 응답 · 사전 작성 템플릿 (LLM 미사용)"
        return f"LLM 응답 · {self.provider} / {self.model}"


class LLMProvider(ABC):
    key: str = "base"
    label: str = "base"
    is_live: bool = True
    supports_tools: bool = False   # True: run_tools() lets the model call our Python tools

    def __init__(self, model: str = ""):
        self.model = model

    @abstractmethod
    def generate(self, messages: list[dict], system: str | None = None, max_tokens: int = 2000) -> LLMResponse:
        """messages: [{"role": "user"|"assistant", "content": str}, ...]"""

    def run_tools(self, system: str, messages: list[dict], tools: list[dict], execute, max_steps: int = 6,
                  max_tokens: int = 4000) -> LLMResponse:
        """Tool-calling loop. tools: [{"name", "description", "parameters"(JSON schema)}];
        execute(name, args) -> (json_text, is_error). Providers without tool support return an error response."""
        return LLMResponse("", self.key, self.model, self.is_live is False, "이 공급자는 도구 호출을 지원하지 않습니다")
