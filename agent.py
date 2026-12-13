"""Provider-neutral agent runner: the LLM chooses tools from services/tools.py and explains their results.

Returns None when the provider cannot call tools (demo mode); the caller then uses the rule-based router,
which calls the same tools. Conversation history is passed as plain text turns only.
"""
from __future__ import annotations

import json

from services import tools
from services.llm.base import LLMProvider, LLMResponse


def text_history(history: list[dict], limit: int = 8) -> list[dict]:
    msgs = [{"role": m["role"], "content": str(m["content"])} for m in history[-limit:]
            if m.get("role") in ("user", "assistant") and m.get("content")]
    while msgs and msgs[0]["role"] != "user":       # the first message must come from the user
        msgs.pop(0)
    return msgs


def run_agent(provider: LLMProvider, system: str, history: list[dict], user_text: str, ctx: tools.ToolContext,
              max_steps: int = 6, max_tokens: int = 4000) -> LLMResponse | None:
    if not provider.is_live or not getattr(provider, "supports_tools", False):
        return None

    def execute(name: str, args: dict) -> tuple[str, bool]:
        result, is_err = tools.run_tool(ctx, name, args)
        return json.dumps(result, ensure_ascii=False), is_err

    msgs = text_history(history) + [{"role": "user", "content": user_text}]
    return provider.run_tools(system, msgs, tools.tool_specs(ctx.audience), execute, max_steps=max_steps, max_tokens=max_tokens)


def fallback_note(provider: LLMProvider, resp: LLMResponse | None) -> str | None:
    """Label shown when a live LLM answer could not be used and the demo router answered instead."""
    if resp is None:
        return None
    if resp.error == "refusal":
        return f"{provider.label}이(가) 답변하지 않아 데모 응답으로 대체"
    return f"{provider.label} 호출 실패({resp.error}) → 데모 응답으로 대체"
