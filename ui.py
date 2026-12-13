"""Shared UI components and styling (KB-inspired yellow / white / warm-gray palette)."""
from __future__ import annotations

from html import escape

import streamlit as st

from core import config
from core.evidence import EVIDENCE_TYPES, evidence_badge

KB_YELLOW = "#FFBC00"
KB_GRAY = "#60584C"

CSS = """
<style>
:root { --kb-yellow:#FFBC00; --kb-yellow-soft:#FFF5D6; --kb-gray:#60584C; --kb-gray-dark:#3F3A33;
        --kb-line:#E4E1DB; --kb-bg:#F7F6F3; --kb-text:#26282C; --kb-muted:#6B6B6B; }
.block-container, [data-testid="stMainBlockContainer"] { padding-top: 3.8rem !important; padding-bottom: 3rem; max-width: 1440px; }
h1, h2, h3 { letter-spacing: -0.01em; }
button[data-testid="stBaseButton-primary"], button[kind="primary"] { color: #26282C !important; font-weight: 600; }
div[data-testid="stSidebarNav"] span { font-size: 0.92rem; }
.disclaimer { background:#FFF9E6; border:1px solid #F1D88A; border-left:4px solid var(--kb-yellow);
              padding:5px 12px; font-size:0.76rem; color:#5B4A16; border-radius:6px; margin-bottom:12px; }
.ev-badge { display:inline-block; padding:1px 8px; border-radius:10px; font-size:0.72rem; font-weight:600;
            border:1px solid; white-space:nowrap; vertical-align:middle; margin-right:4px; }
.tag { display:inline-block; padding:2px 9px; border-radius:4px; font-size:0.72rem; font-weight:700; margin-right:6px; vertical-align:middle; }
.tag-asis { background:#EDEFF2; color:#46505E; border:1px solid #CDD3DB; }
.tag-tobe { background:var(--kb-yellow-soft); color:#7A5700; border:1px solid #EFCB5C; }
.tag-sim { background:#EFE9FF; color:#4B3A8C; border:1px solid #D2C6F5; }
.page-title { font-size:1.65rem; font-weight:800; color:var(--kb-text); margin:0 0 2px 0; }
.page-sub { color:var(--kb-muted); font-size:0.93rem; margin-bottom:10px; }
.card { border:1px solid var(--kb-line); border-radius:10px; padding:16px 18px; background:#fff; height:100%; }
.card h4 { margin:0 0 6px 0; font-size:1.02rem; }
.card p { margin:0; color:#555; font-size:0.88rem; line-height:1.5; }
.kpi { border:1px solid var(--kb-line); border-radius:10px; padding:12px 14px; background:#fff; min-height:104px; margin-bottom:8px; }
.kpi .label { color:var(--kb-muted); font-size:0.78rem; }
.kpi .value { font-size:1.35rem; font-weight:800; color:var(--kb-text); }
.kpi .value.small { font-size:1.0rem; line-height:1.35; padding:4px 0; }
.kpi .sub { color:var(--kb-muted); font-size:0.75rem; }
.muted { color:var(--kb-muted); font-size:0.85rem; }
/* Legacy core-banking toolbar (staff screen) */
.legacy-bar { background:#F3F2EF; border:1px solid #D9D5CD; border-radius:8px; padding:10px 16px; font-weight:700; color:#3F3A33; }
/* KB GenAI window */
.st-key-genai_window { border:1px solid #CBC5BA; border-radius:10px; background:#fff; padding:0 !important;
                       box-shadow:0 6px 18px rgba(60,50,30,.08); overflow:hidden; }
.st-key-genai_titlebar { background:var(--kb-gray); padding:8px 14px 6px 14px; }
.st-key-genai_titlebar p, .st-key-genai_titlebar span { color:#fff !important; }
.st-key-genai_body { padding:12px 16px 16px 16px; }
.st-key-genai_nav { border-right:1px solid var(--kb-line); padding-right:10px; }
.st-key-genai_nav [data-testid="stVerticalBlock"] { gap:0.12rem; }
.st-key-genai_nav button { justify-content:flex-start !important; text-align:left; padding:2px 10px; min-height:2.0rem; }
.st-key-genai_nav button > div, .st-key-genai_nav button p { justify-content:flex-start !important; text-align:left !important; width:100%; }
.nav-group { font-weight:800; font-size:0.95rem; margin:14px 0 4px 2px; color:#3F3A33; border-bottom:2px solid #3F3A33; display:inline-block; }
.nav-group.tobe { color:#7A5700; border-color:var(--kb-yellow); }
/* Mobile phone frame (customer screen) */
.st-key-phone_frame { max-width:430px; margin:0 auto; border:11px solid #1E1E1E; border-radius:42px; background:#fff;
                      padding:14px 14px 18px 14px !important; box-shadow:0 14px 34px rgba(0,0,0,.16); min-height:780px; }
.phone-status { display:flex; justify-content:space-between; font-weight:700; font-size:0.85rem; padding:0 8px 4px 8px; }
.phone-header { display:flex; justify-content:space-between; align-items:center; padding:4px 4px 8px 4px; border-bottom:1px solid #F0EEEA; margin-bottom:8px; }
.phone-header .title { font-size:1.15rem; font-weight:600; }
.phone-header .icons { color:#555; font-size:0.8rem; }
.st-key-phone_frame button { border-radius:22px; }
.st-key-phone_frame button[data-testid="stBaseButton-secondary"] { justify-content:flex-start; padding-left:16px; }
.st-key-phone_frame button[data-testid="stBaseButton-secondary"] > div { justify-content:flex-start; }
.bubble-user { background:#F1F2F4; border-radius:22px; padding:10px 16px; margin:8px 0 8px 18%; font-size:0.95rem; line-height:1.5; }
.ai-icon { width:26px; height:26px; border-radius:50%; background:conic-gradient(#FFD54F,#7ED6A5,#6EC6F0,#FFD54F);
           display:inline-block; margin:8px 0 4px 0; }
.src-badge { display:inline-block; font-size:0.7rem; padding:1px 8px; border-radius:10px; margin:2px 0 6px 0; }
.src-demo { background:#EEEEEE; color:#555; border:1px solid #D5D5D5; }
.src-llm { background:#E6F4EA; color:#1E5E34; border:1px solid #B9DEC4; }
.ai-note { color:#777; font-size:0.75rem; margin-top:4px; }
.notif { border:1px solid var(--kb-line); border-radius:14px; padding:12px 14px; margin-bottom:10px; background:#fff; }
.notif.unread { border-left:4px solid var(--kb-yellow); }
.notif .ttl { font-weight:700; font-size:0.95rem; }
.notif .meta { color:#888; font-size:0.72rem; margin-bottom:4px; }
.pcard { border:1px solid #F1D88A; background:#FFFBEF; border-radius:14px; padding:10px 14px; margin-bottom:8px; }
.pcard .meta { color:#8A6D1E; font-size:0.72rem; } .pcard .ttl { font-weight:700; font-size:0.93rem; }
/* Version 3: 오늘의 맞춤 금융 제안 (customer AI main screen) */
.prop-section { display:flex; justify-content:space-between; align-items:baseline; margin:2px 2px 8px 2px; }
.prop-section .ttl { font-weight:800; font-size:1.05rem; color:var(--kb-text); }
.prop-section .muted { font-size:0.72rem; }
.prop-card { border:1px solid #F1D88A; background:linear-gradient(180deg,#FFF8E1 0%,#FFFFFF 46%); border-radius:18px;
             padding:14px 16px 12px 16px; margin-bottom:10px; box-shadow:0 2px 8px rgba(120,90,10,.06); }
.prop-card.req { border-color:#CFE3F5; background:linear-gradient(180deg,#EEF6FD 0%,#FFFFFF 46%); }
.prop-top { display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }
.prop-chip { font-size:0.68rem; font-weight:700; border-radius:10px; padding:2px 8px; }
.prop-chip.bank { background:var(--kb-yellow-soft); color:#7A5700; border:1px solid #EFCB5C; }
.prop-chip.req { background:#E3F0FB; color:#1F4F7A; border:1px solid #B9D5EE; }
.prop-type { font-size:0.7rem; color:#6B6B6B; }
.prop-head { font-size:0.8rem; color:#6B6B6B; }
.prop-title { font-weight:800; font-size:1.08rem; margin:1px 0 8px 0; color:var(--kb-text); }
.prop-reason { font-size:0.84rem; line-height:1.5; color:#3F3A33; background:#FFFFFF; border:1px solid #F0EEEA; border-radius:10px;
               padding:8px 10px; margin-bottom:10px; }
.prop-reason b { display:block; font-size:0.72rem; color:#8A6D1E; margin-bottom:2px; }
.prop-product { font-weight:700; font-size:0.92rem; margin-bottom:6px; }
.prop-grid { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
.prop-grid > div { background:#FAF9F6; border-radius:10px; padding:7px 10px; }
.prop-grid span { display:block; font-size:0.7rem; color:#6B6B6B; }
.prop-grid b { font-size:1.02rem; color:var(--kb-text); }
.prop-grid small { display:block; font-size:0.66rem; color:#888; }
.prop-basis { font-size:0.68rem; color:#888; margin-top:6px; }
.prop-done { font-size:0.75rem; color:#1E5E34; background:#E6F4EA; border-radius:8px; padding:4px 8px; margin-top:6px; }
.prop-foot { font-size:0.66rem; color:#999; margin-top:6px; }
.prop-empty { border:1px dashed #E2D6B0; border-radius:14px; padding:14px; background:#FFFCF3; color:#6B5A2A; font-size:0.85rem;
              line-height:1.55; margin-bottom:12px; }
[class*="st-key-prop_actions_"] button { justify-content:center !important; padding-left:0 !important; }
[class*="st-key-prop_actions_"] button p { font-size:0.82rem; }
.consult-chip { font-size:0.76rem; background:var(--kb-yellow-soft); color:#7A5700; border:1px solid #EFCB5C; border-radius:12px;
                padding:4px 10px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.st-key-chat_topbar button p { font-size:0.82rem; }
.stepper { display:flex; flex-wrap:wrap; gap:4px; margin:4px 0 6px 0; }
.stepper .stp { flex:1 1 92px; border:1px solid var(--kb-line); border-radius:8px; padding:5px 7px; background:#FAFAF8; color:#9A9A9A;
                font-size:0.74rem; line-height:1.3; }
.stepper .stp small { display:block; font-size:0.66rem; }
.stepper .stp.done { background:var(--kb-yellow-soft); border-color:#EFCB5C; color:#5B4A16; font-weight:600; }
.stepper .stp.goal { background:#E6F4EA; border-color:#B9DEC4; color:#1E5E34; }
.stepper .stp.stop { background:#FDECEC; border-color:#F3C4C4; color:#8A1F1F; }
.status-wrap { overflow-x:auto; }
.status-tbl { width:100%; border-collapse:collapse; font-size:0.8rem; }
.status-tbl th { background:#F7F6F3; color:#5B5B5B; font-weight:600; padding:6px 6px; border-bottom:1px solid var(--kb-line);
                 text-align:left; line-height:1.25; vertical-align:bottom; word-break:keep-all; }
.status-tbl td { padding:6px 6px; border-bottom:1px solid #F0EEEA; white-space:nowrap; }
.greet { font-weight:800; font-size:1.12rem; margin:14px 2px 8px 2px; color:var(--kb-text); }
.panel-title { font-weight:800; font-size:1.0rem; }
.check-ok { color:#1E7A3C; font-weight:700; } .check-ng { color:#B42318; font-weight:700; }
.flow { display:flex; gap:8px; flex-wrap:wrap; align-items:stretch; }
.flow .step { flex:1; min-width:140px; border:1px solid var(--kb-line); border-radius:8px; padding:10px; background:#fff; font-size:0.82rem; }
.flow .step b { display:block; margin-bottom:4px; }
/* Staff screen */
.st-key-genai_subnav { margin:0 0 4px 10px; padding-left:8px; border-left:2px solid var(--kb-yellow); }
.st-key-genai_subnav button { min-height:1.8rem !important; font-size:0.86rem; }
.st-key-genai_subnav button p { font-size:0.86rem; }
.trace { color:#7A7A7A; font-size:0.72rem; margin-left:6px; }
.need { padding:6px 10px; border:1px solid var(--kb-line); border-radius:8px; margin-bottom:6px; background:#fff; font-size:0.9rem; }
.ref-tag { font-size:0.72rem; font-weight:600; color:#6B6B6B; background:#EEEEEE; border-radius:4px; padding:2px 8px; vertical-align:middle; }
.est { font-size:0.68rem; color:#7A5700; background:var(--kb-yellow-soft); border-radius:3px; padding:0 5px; margin-left:4px; }
ul.reasons { margin:0 0 6px 0; padding-left:1.1rem; font-size:0.9rem; line-height:1.6; }
/* Home */
.home-hero { margin:8px 0 18px 0; }
.home-card h3 { margin:2px 0 2px 0; font-size:1.35rem; }
.home-card p { color:var(--kb-muted); margin:0 0 10px 0; font-size:0.9rem; }
.home-card ul { margin:0 0 6px 0; padding-left:1.1rem; color:#3F3A33; font-size:0.92rem; line-height:1.75; }
.hc-label { display:inline-block; font-size:0.7rem; font-weight:700; letter-spacing:0.06em; color:#7A5700;
            background:var(--kb-yellow-soft); border-radius:4px; padding:2px 8px; margin-bottom:6px; }
.st-key-home_staff, .st-key-home_customer { border-top:4px solid var(--kb-yellow) !important; padding:6px 8px; }
.empty-state { border:1px dashed #CFCAC0; border-radius:10px; padding:18px; background:#FBFAF8; color:#555; font-size:0.9rem; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def disclaimer_banner() -> None:
    st.markdown(f'<div class="disclaimer">{escape(config.DISCLAIMER_SHORT)}</div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", tags: list[str] | None = None) -> None:
    tag_html = "".join(tag(t) for t in (tags or []))
    st.markdown(f'<div class="page-title">{escape(title)}</div>', unsafe_allow_html=True)
    if subtitle or tag_html:
        st.markdown(f'<div class="page-sub">{tag_html}{escape(subtitle)}</div>', unsafe_allow_html=True)


def tag(kind: str) -> str:
    mapping = {
        "asis": ("tag-asis", "AS-IS 구조 재현"),
        "tobe": ("tag-tobe", "TO-BE 연구진 추가 기능"),
        "sim": ("tag-sim", "가상 시뮬레이션"),
    }
    cls, label = mapping.get(kind, ("tag-asis", kind))
    return f'<span class="tag {cls}">{label}</span>'


def ev(code: str) -> str:
    return evidence_badge(code)


def est() -> str:
    """Subtle marker for an estimate based on a research assumption."""
    return '<span class="est">추정</span>'


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", evidence: str | None = None, small: bool = False) -> None:
    badge = ev(evidence) if evidence else ""
    vcls = "value small" if small else "value"
    html(f'<div class="kpi"><div class="label">{escape(label)} {badge}</div><div class="{vcls}">{escape(value)}</div>'
         f'<div class="sub">{escape(sub)}</div></div>')


def source_badge(resp) -> str:
    cls = "src-demo" if resp.is_demo else "src-llm"
    extra = f" · {escape(resp.error)}" if getattr(resp, "error", None) else ""
    return f'<span class="src-badge {cls}">{escape(resp.source_label)}{extra}</span>'


def evidence_legend() -> None:
    html(" ".join(evidence_badge(k) for k in EVIDENCE_TYPES))


def empty_state(text: str) -> None:
    html(f'<div class="empty-state">{text}</div>')
