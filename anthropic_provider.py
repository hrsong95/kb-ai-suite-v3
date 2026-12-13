"""Anthropic Claude provider (official `anthropic` Python SDK).

The API key is read from the ANTHROPIC_API_KEY environment variable or Streamlit secrets; it is never written
in code. Model: ANTHROPIC_MODEL (default claude-opus-5-5). Optional ANTHROPIC_EFFORT (low|medium|high) trades
answer depth against latency; when unset the model's default is used.

Requests opt into server-side fallback (beta "server-side-fallback-2026-07-01", fallbacks="default"): if the
primary model declines a request, the API retries it on a fallback model. Older SDKs without that parameter
fall back to a plain request.
"""
from __future__ import annotations

from typing import Callable

from services.llm.base import LLMProvider, LLMResponse

DEFAULT_MODEL = "claude-opus-5-5"
REFUSAL_TEXT = "요청하신 내용에는 답변할 수 없습니다."


class AnthropicProvider(LLMProvider):
    key = "anthropic"
    label = "Anthropic Claude"
    supports_tools = True

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, effort: str | None = None):
        super().__init__(model or DEFAULT_MODEL)
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=api_key)
        self.effort = effort if effort in ("low", "medium", "high", "xhigh", "max") else None

    # -------------------------------------------------------------- low level
    def _create(self, **kwargs):
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        try:
            return self.client.beta.messages.create(**kwargs, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        except TypeError:  # older SDK without the `fallbacks` parameter
            try:
                return self.client.messages.create(**kwargs)
            except TypeError:  # very old SDK without `output_config`
                kwargs.pop("output_config", None)
                return self.client.messages.create(**kwargs)

    def _error(self, e: Exception) -> LLMResponse:
        a = self._anthropic
        if isinstance(e, a.AuthenticationError):
            msg = "API Key 인증 실패"
        elif isinstance(e, a.RateLimitError):
            msg = "요청 한도 초과 (잠시 후 다시 시도)"
        elif isinstance(e, a.APIStatusError):
            msg = f"API 오류 {e.status_code}"
        elif isinstance(e, a.APIConnectionError):
            msg = "네트워크 연결 오류"
        else:
            raise e
        return LLMResponse("", self.key, self.model, False, msg)

    @staticmethod
    def _text(resp) -> str:
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()

    # -------------------------------------------------------------- plain generation
    def generate(self, messages: list[dict], system: str | None = None, max_tokens: int = 2000) -> LLMResponse:
        kwargs = {"model": self.model, "max_tokens": max(max_tokens, 1024), "messages": messages}
        if system:
            kwargs["system"] = system
        try:
            resp = self._create(**kwargs)
        except (self._anthropic.APIError, self._anthropic.APIConnectionError) as e:
            return self._error(e)
        if resp.stop_reason == "refusal":
            return LLMResponse(REFUSAL_TEXT, self.key, self.model, False, "refusal")
        return LLMResponse(self._text(resp) or "(빈 응답)", self.key, self.model, False)

    # -------------------------------------------------------------- tool use (manual agent loop)
    def run_tools(self, system: str, messages: list[dict], tools: list[dict],
                  execute: Callable[[str, dict], tuple[str, bool]], max_steps: int = 6, max_tokens: int = 4000) -> LLMResponse:
        """Let Claude call our Python tools until it answers. `execute(name, input)` returns (json_text, is_error)."""
        specs = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
        msgs = list(messages)
        try:
            for _ in range(max_steps):
                resp = self._create(model=self.model, max_tokens=max_tokens, system=system, messages=msgs, tools=specs)
                if resp.stop_reason == "refusal":
                    return LLMResponse(REFUSAL_TEXT, self.key, self.model, False, "refusal")
                if resp.stop_reason == "pause_turn":          # server paused a long turn: send it back to continue
                    msgs.append({"role": "assistant", "content": resp.content})
                    continue
                uses = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]
                if not uses:
                    return LLMResponse(self._text(resp) or "(빈 응답)", self.key, self.model, False)
                if resp.stop_reason == "max_tokens":         # tool input may be cut off: do not run it
                    return LLMResponse("", self.key, self.model, False, "응답 길이 한도 초과")
                # keep the assistant turn unchanged (including thinking blocks), then answer every tool call
                msgs.append({"role": "assistant", "content": resp.content})
                results = []
                for b in uses:
                    out, is_err = execute(b.name, dict(b.input or {}))
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": is_err})
                msgs.append({"role": "user", "content": results})
            return LLMResponse("", self.key, self.model, False, "도구 호출 단계 한도 초과")
        except (self._anthropic.APIError, self._anthropic.APIConnectionError) as e:
            return self._error(e)
