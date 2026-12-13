"""KB Banking AI Suite — KAIST Finance MBA research prototype (version 2).

Run:  streamlit run app.py
Researcher menu:  set RESEARCHER_MODE=1 (run_windows_researcher.bat) or open  http://localhost:8501/?mode=researcher
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="KB Banking AI Suite · 연구용 프로토타입", page_icon=":material/account_balance:", layout="wide")

from core import access, config, database, ui  # noqa: E402
from services import nudges, simulation, time_engine  # noqa: E402
from services.llm import factory  # noqa: E402


@st.cache_resource(show_spinner="가상 데이터베이스를 준비하는 중...")
def _bootstrap(db_path: str) -> bool:
    database.init_db()          # creates missing tables and migrates a version-1 database in place
    return True


_bootstrap(str(config.DB_PATH))
if not database.is_initialized():  # e.g. the DB file was deleted while the app was running
    database.init_db()
ui.inject_css()

researcher = access.researcher_mode()
configured = [p["key"] for p in factory.available_providers() if p["configured"]]
if st.session_state.get("llm_provider") not in configured:
    st.session_state["llm_provider"] = factory.default_provider_key()

service_pages = [
    st.Page("views/home.py", title="홈", icon=":material/home:", default=True),
    st.Page("views/staff_ai.py", title="직원용 AI 업무지원", icon=":material/badge:"),
    st.Page("views/customer_ai.py", title="고객용 AI 금융비서", icon=":material/smartphone:"),
]
if researcher:
    pg = st.navigation({
        "서비스": service_pages,
        "연구자 설정": [st.Page("views/researcher.py", title="연구자 설정", icon=":material/tune:")],
        "보존된 연구 화면": [
            st.Page("views/research/as_is.py", title="AS-IS 현황 분석", icon=":material/fact_check:"),
            st.Page("views/research/analytics.py", title="성과·경제성 분석", icon=":material/monitoring:"),
            st.Page("views/research/data_center.py", title="데이터·근거 관리", icon=":material/database:"),
        ],
    })
else:
    pg = st.navigation(service_pages)

# ---------------------------------------------------------------- common sidebar
with st.sidebar:
    st.markdown(f"**{config.APP_NAME}**")
    st.caption(config.APP_SUBTITLE)
    prov = {p["key"]: p for p in factory.available_providers()}[st.session_state["llm_provider"]]
    if prov["key"] == "demo":
        st.caption(":material/smart_toy: AI 연결: 데모 모드 (LLM 미연결)")
    else:
        st.caption(f":material/smart_toy: AI 연결: {prov['label']} · {prov['model']}")
    if researcher:
        st.divider()
        s = simulation.get_sim_state()
        st.markdown("**가상 시뮬레이션**")
        st.caption(f"{simulation.sim_date().isoformat()} · {s['step']}주차 · {simulation.SCENARIOS[s['scenario']][0]}  \n"
                   f"넛지 검토 대기 {nudges.pending_count()}건 · 실시간 모니터링 아님")
        b1, b2 = st.columns(2)
        if b1.button("+1주", key="side_adv1", width="stretch", disabled=s["step"] >= config.SIM_MAX_WEEKS):
            st.session_state["last_events"] = time_engine.advance(1)
            st.rerun()
        if b2.button("+4주", key="side_adv4", width="stretch", disabled=s["step"] >= config.SIM_MAX_WEEKS):
            st.session_state["last_events"] = time_engine.advance(4)
            st.rerun()

ui.disclaimer_banner()
pg.run()
