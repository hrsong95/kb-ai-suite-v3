"""OpenAI provider and OpenAI-compatible local provider (open-weight models via Ollama, vLLM, LM Studio).

Keys and endpoints come from environment variables / Streamlit secrets:
    OPENAI_API_KEY, OPENAI_MODEL
    LOCAL_LLM_BASE_URL (e.g. http://localhost:11434/v1 for Ollama), LOCAL_LLM_MODEL (e.g. qwen2.5:7b)
Tool calling uses the Chat Completions function-calling format.
"""
from __future__ import annotations

import json
from typing import Callable

from services.llm.base import LLMProvider, LLMResponse

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


class OpenAIProvider(LLMProvider):
    key = "openai"
    label = "OpenAI"
    supports_tools = True

    def __init__(self, api_key: str, model: str = DEFAULT_OPENAI_MODEL, base_url: str | None = None):
        super().__init__(model or DEFAULT_OPENAI_MODEL)
        import openai

        self._openai = openai
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url) if base_url else openai.OpenAI(api_key=api_key)

    def _create(self, msgs: list[dict], max_tokens: int, tools: list[dict] | None = None):
        extra = {"tools": tools} if tools else {}
        return self.client.chat.completions.create(model=self.model, messages=msgs, max_completion_tokens=max_tokens, **extra)

    def _error(self, e: Exception) -> LLMResponse:
        o = self._openai
        if isinstance(e, o.AuthenticationError):
            msg = "API Key 인증 실패"
        elif isinstance(e, o.RateLimitError):
            msg = "요청 한도 초과"
        elif isinstance(e, o.APIStatusError):
            msg = f"API 오류 {e.status_code}"
        elif isinstance(e, o.APIConnectionError):
            msg = "네트워크 연결 오류 (서버 주소 확인)"
        else:
            raise e
        return LLMResponse("", self.key, self.model, False, msg)

    def generate(self, messages: list[dict], system: str | None = None, max_tokens: int = 2000) -> LLMResponse:
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        try:
            resp = self._create(msgs, max_tokens)
        except (self._openai.APIError, self._openai.APIConnectionError) as e:
            return self._error(e)
        text = (resp.choices[0].message.content or "").strip()
        return LLMResponse(text or "(빈 응답)", self.key, self.model, False)

    def run_tools(self, system: str, messages: list[dict], tools: list[dict],
                  execute: Callable[[str, dict], tuple[str, bool]], max_steps: int = 6, max_tokens: int = 2000) -> LLMResponse:
        """Function-calling loop. `execute(name, args)` returns (json_text, is_error)."""
        specs = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
                 for t in tools]
        msgs = [{"role": "system", "content": system}] + list(messages)
        try:
            for _ in range(max_steps):
                m = self._create(msgs, max_tokens, specs).choices[0].message
                calls = m.tool_calls or []
                if not calls:
                    return LLMResponse((m.content or "").strip() or "(빈 응답)", self.key, self.model, False)
                msgs.append({"role": "assistant", "content": m.content or "",
                             "tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls]})
                for c in calls:
                    try:
                        args = json.loads(c.function.arguments or "{}")
                    except json.JSONDecodeError:
                        out = json.dumps({"오류": "도구 인자가 올바른 JSON이 아닙니다."}, ensure_ascii=False)
                    else:
                        out, _ = execute(c.function.name, args if isinstance(args, dict) else {})
                    msgs.append({"role": "tool", "tool_call_id": c.id, "content": out})
            return LLMResponse("", self.key, self.model, False, "도구 호출 단계 한도 초과")
        except (self._openai.APIError, self._openai.APIConnectionError) as e:
            return self._error(e)


class LocalOpenAICompatibleProvider(OpenAIProvider):
    """Open-weight model served locally through an OpenAI-compatible endpoint (tool support depends on the model)."""

    key = "local"
    label = "공개 가중치 LLM (로컬)"

    def __init__(self, base_url: str, model: str):
        super().__init__(api_key="not-needed", model=model, base_url=base_url)

    def _create(self, msgs: list[dict], max_tokens: int, tools: list[dict] | None = None):
        # Many local servers only understand the classic `max_tokens` field.
        extra = {"tools": tools} if tools else {}
        return self.client.chat.completions.create(model=self.model, messages=msgs, max_tokens=max_tokens, **extra)
