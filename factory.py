"""Choose an LLM provider from environment variables / Streamlit secrets.

Order of key lookup: environment variable first, then .streamlit/secrets.toml.
No key -> demo provider (the app still works with synthetic data).
"""
from __future__ import annotations

import os

from services.llm.base import LLMProvider, LLMResponse
from services.llm.demo_provider import DemoProvider


def get_secret(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets file or not running inside Streamlit
        pass
    return default


def available_providers() -> list[dict]:
    """List of providers with whether they are configured."""
    return [
        {"key": "anthropic", "label": "Anthropic Claude", "configured": bool(get_secret("ANTHROPIC_API_KEY")),
         "model": get_secret("ANTHROPIC_MODEL", "claude-opus-5-5")},
        {"key": "openai", "label": "OpenAI", "configured": bool(get_secret("OPENAI_API_KEY")),
         "model": get_secret("OPENAI_MODEL", "gpt-4o-mini")},
        {"key": "local", "label": "공개 가중치 LLM (로컬 서버)", "configured": bool(get_secret("LOCAL_LLM_BASE_URL")),
         "model": get_secret("LOCAL_LLM_MODEL", "qwen2.5:7b")},
        {"key": "demo", "label": "데모 모드 (LLM 미연결)", "configured": True, "model": "template"},
    ]


def default_provider_key() -> str:
    preferred = get_secret("DEFAULT_LLM_PROVIDER")
    configured = [p["key"] for p in available_providers() if p["configured"]]
    if preferred in configured:
        return preferred
    return configured[0] if configured else "demo"


def build_provider(key: str) -> LLMProvider:
    try:
        if key == "anthropic" and get_secret("ANTHROPIC_API_KEY"):
            from services.llm.anthropic_provider import AnthropicProvider

            return AnthropicProvider(get_secret("ANTHROPIC_API_KEY"), get_secret("ANTHROPIC_MODEL", "claude-opus-5-5"),
                                     get_secret("ANTHROPIC_EFFORT") or None)
        if key == "openai" and get_secret("OPENAI_API_KEY"):
            from services.llm.openai_provider import OpenAIProvider

            return OpenAIProvider(get_secret("OPENAI_API_KEY"), get_secret("OPENAI_MODEL", "gpt-4o-mini"))
        if key == "local" and get_secret("LOCAL_LLM_BASE_URL"):
            from services.llm.openai_provider import LocalOpenAICompatibleProvider

            return LocalOpenAICompatibleProvider(get_secret("LOCAL_LLM_BASE_URL"), get_secret("LOCAL_LLM_MODEL", "qwen2.5:7b"))
    except ImportError:
        pass  # SDK not installed -> demo
    return DemoProvider()


def get_provider() -> LLMProvider:
    """Provider selected in the sidebar (stored in session state), else the default."""
    key = None
    try:
        import streamlit as st

        key = st.session_state.get("llm_provider")
    except Exception:
        pass
    return build_provider(key or default_provider_key())


def generate_with_fallback(provider: LLMProvider, messages: list[dict], system: str | None, fallback_text: str,
                           max_tokens: int = 2000) -> LLMResponse:
    """Call a live provider; on error return the pre-written fallback text, labelled as demo."""
    if not provider.is_live:
        return LLMResponse(fallback_text, "demo", "template", True)
    resp = provider.generate(messages, system=system, max_tokens=max_tokens)
    if resp.error or not resp.text:
        return LLMResponse(fallback_text, "demo", "template", True, error=f"{provider.label} 호출 실패: {resp.error}")
    return resp
