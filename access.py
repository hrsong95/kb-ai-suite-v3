"""Researcher-mode gate.

General users see only 홈 / 직원용 AI / 고객용 AI. The researcher menu (simulation control, LLM settings,
experiment logs, data reset, preserved research screens) is hidden unless one of these is set:

* environment variable or Streamlit secret RESEARCHER_MODE=1  (run_windows_researcher.bat sets it)
* URL query parameter ?mode=researcher  (?mode=user switches back to the general view)

This is a convenience switch for a research demo, not an access-control mechanism.
"""
from __future__ import annotations

TRUE_VALUES = {"1", "true", "yes", "on"}


def _env_flag() -> bool:
    from services.llm.factory import get_secret

    return get_secret("RESEARCHER_MODE", "").strip().lower() in TRUE_VALUES


def researcher_mode() -> bool:
    import streamlit as st

    mode = str(st.query_params.get("mode", "")).lower()
    if mode == "researcher":
        st.session_state["researcher_mode"] = True
    elif mode == "user":
        st.session_state["researcher_mode"] = False
    if "researcher_mode" not in st.session_state:
        st.session_state["researcher_mode"] = _env_flag()
    return bool(st.session_state["researcher_mode"])
