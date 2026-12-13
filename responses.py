"""Customer reactions to proposals (bank nudges and customer-requested alerts) — the nudge event log.

Version 3 separates the events needed for later nudge-performance analysis:

  impression         넛지 카드·알림이 화면에 표시됨 (가상일 · 화면 위치별 하루 1회)
  open               고객이 직접 눌러 내용을 확인함 ("추천 이유 보기", 알림 "자세히 보기")
  click              상품 상세정보 조회 · 상품 비교 버튼
  engagement         넛지와 관련한 AI 추가 상담 (상담 시작 버튼, 넛지 맥락의 후속 질문)
  conversion_intent  가입 의향 표시 — 실제 가입이 아님 (is_actual_enrollment는 항상 0)
  dismissal          추천 거절 · 알림 해제

Every row stores the customer, the notification / nudge, the nudge type, when the proposal occurred and when the
reaction happened (virtual date + real timestamp). A dedupe key with a unique index keeps reruns and page refreshes
from storing the same event twice. All rows are demo records (is_demo=1): they are not marketing results of real
customers.
"""
from __future__ import annotations

import hashlib
from datetime import date, timedelta

import pandas as pd

from core import config, database
from services import alerts, simulation

# The eight reaction buttons of version 2 (labels kept for compatibility)
ACTIONS = {
    "opened": "알림 열람",
    "detail": "상품 상세정보 조회",
    "compare": "상품 비교",
    "ask_ai": "AI 추가 상담",
    "watchlist": "관심상품 등록",
    "apply_intent": "가입 의향 표시 (실제 가입 아님)",
    "declined": "추천 거절",
    "alert_off": "알림 해제",
}
# Events added in version 3
EXTRA_ACTIONS = {
    "impression": "노출 (화면에 표시됨)",
    "chat_followup": "AI 후속 질문",
    "snooze": "나중에 보기",
}
ALL_ACTIONS = {**ACTIONS, **EXTRA_ACTIONS}
EVENT_TYPES = {"impression": "노출", "open": "열람", "click": "클릭", "engagement": "상담", "conversion_intent": "가입 의향",
               "dismissal": "거절", "other": "기타"}
ACTION_EVENT = database.ACTION_EVENT_TYPES
SURFACES = {"home_card": "AI 비서 메인 화면 카드", "inbox": "알림함", "chat": "AI 대화", "": "-"}
# a click, a consultation or an intent means the customer looked at the proposal: an 'open' is stored first if missing
_IMPLIES_OPEN = {"detail", "compare", "ask_ai", "chat_followup", "apply_intent", "watchlist"}
# mapping to the version-1 nudge_responses codes (kept for the preserved analysis screens; impressions are not copied)
_LEGACY = {"opened": "viewed", "detail": "detail", "apply_intent": "apply_intent", "declined": "dismissed",
           "ask_ai": "question", "watchlist": "interested", "compare": "detail", "alert_off": "dismissed"}


def _dedupe_key(action: str, notification_id: int | None, surface: str, detail: str, sim_d: str, customer_id: str) -> str:
    target = notification_id if notification_id else f"{customer_id}:{detail}"
    if action == "impression":
        return f"impression:{target}:{surface}:{sim_d}"
    if action == "snooze":
        return f"snooze:{target}:{sim_d}"
    if action == "chat_followup":
        return f"chat:{target}:{hashlib.sha1(detail.strip().encode()).hexdigest()[:12]}"
    return f"{action}:{target}"


def _exists(key: str) -> bool:
    return database.scalar("SELECT COUNT(*) FROM customer_responses WHERE dedupe_key=?", (key,)) > 0


def record(customer_id: str, action: str, notification_id: int | None = None, detail: str = "",
           once: bool = False, surface: str = "") -> int | None:
    """Store one event; returns its id, or None when the same event was already stored.

    `once` is kept for version-2 callers; every action is deduplicated by its own rule (see _dedupe_key).
    """
    if action not in ALL_ACTIONS:
        raise ValueError(f"알 수 없는 반응 유형: {action}")
    n = database.query_one("SELECT * FROM notifications WHERE notification_id=?", (notification_id,)) if notification_id else None
    if notification_id and not n:
        raise ValueError("알림을 찾을 수 없습니다.")
    if n and n["customer_id"] != customer_id:
        raise PermissionError("다른 고객의 알림에는 반응을 기록할 수 없습니다.")
    sim_d = simulation.sim_date().isoformat()
    key = _dedupe_key(action, notification_id, surface, detail, sim_d, customer_id)
    if _exists(key):
        return None
    if n and action in _IMPLIES_OPEN:
        record(customer_id, "opened", notification_id, "다른 버튼을 눌러 확인", surface=surface)
    nudge_id = n["related_id"] if n and n["category"] == "nudge" else None
    rule_id = n["related_id"] if n and n["category"] != "nudge" else None
    try:
        rid = database.execute(
            "INSERT INTO customer_responses (customer_id, notification_id, nudge_id, rule_id, source_type, notification_category, "
            "action, event_type, nudge_type, surface, product_id, detail, is_actual_enrollment, is_demo, occurred_sim_date, "
            "dedupe_key, created_at, sim_date) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0,1,?,?,?,?)",
            (customer_id, notification_id, nudge_id, rule_id, n["source_type"] if n else None, n["category"] if n else None,
             action, ACTION_EVENT[action], alerts.nudge_type(n) if n else None, surface, n["product_id"] if n else None,
             detail, n["sim_date"] if n else None, key, database.now_str(), sim_d),
        )
    except Exception:  # unique index: a concurrent rerun stored it first
        if _exists(key):
            return None
        raise
    if n and action == "opened":
        alerts.mark_read(notification_id)
    if nudge_id and action in _LEGACY:
        database.execute(
            "INSERT INTO nudge_responses (nudge_id, customer_id, action, detail, created_at, sim_date) VALUES (?,?,?,?,?,?)",
            (nudge_id, customer_id, _LEGACY[action], detail, database.now_str(), sim_d))
    return rid


def snooze(customer_id: str, notification_id: int) -> int | None:
    """'나중에 보기': hide the card from the main screen for SNOOZE_DAYS virtual days (it stays in the inbox)."""
    until = (simulation.sim_date() + timedelta(days=config.SNOOZE_DAYS)).isoformat()
    return record(customer_id, "snooze", notification_id, until, surface="home_card")


def snoozed_until(notification_id: int) -> date | None:
    v = database.scalar("SELECT MAX(detail) FROM customer_responses WHERE notification_id=? AND action='snooze'", (notification_id,))
    return date.fromisoformat(v) if v else None


def done_actions(notification_id: int) -> set[str]:
    return {r["action"] for r in database.query_all("SELECT action FROM customer_responses WHERE notification_id=?", (notification_id,))}


def done_events(notification_id: int) -> set[str]:
    return {r["event_type"] for r in database.query_all("SELECT event_type FROM customer_responses WHERE notification_id=?",
                                                        (notification_id,))}


def for_nudge(nudge_id: int) -> list[dict]:
    """Customer reactions to a bank nudge (impressions excluded)."""
    return database.query_all("SELECT * FROM customer_responses WHERE nudge_id=? AND action<>'impression' ORDER BY response_id",
                              (nudge_id,))


# ------------------------------------------------------------------ staff view: status of one nudge after approval
STAGES = [("draft", "검토 대기"), ("approved", "승인"), ("impression", "고객 화면 표시"), ("open", "고객 열람"),
          ("click", "상품 상세정보 조회"), ("engagement", "추가 AI 상담"), ("conversion_intent", "가입 의향"), ("dismissal", "추천 거절")]


def nudge_status(nudge: dict) -> list[dict]:
    """Stage list for one nudge: [{key, label, done, date, detail}]; dates are virtual dates (first occurrence)."""
    first = {}
    rows = database.query_all(
        "SELECT r.event_type, r.action, r.sim_date FROM customer_responses r JOIN notifications n ON n.notification_id=r.notification_id "
        "WHERE n.category='nudge' AND n.related_id=? ORDER BY r.response_id", (nudge["nudge_id"],))
    for r in rows:
        first.setdefault(r["event_type"], (r["sim_date"], ALL_ACTIONS.get(r["action"], r["action"])))
    out = [{"key": "draft", "label": "검토 대기", "done": True, "date": nudge["created_sim_date"], "detail": nudge.get("created_by") or ""}]
    if nudge["status"] == "rejected":
        out.append({"key": "approved", "label": "반려", "done": True, "date": (nudge.get("reviewed_at") or "")[:10], "detail": "반려"})
        return out
    out.append({"key": "approved", "label": "승인", "done": nudge["status"] == "delivered", "date": nudge.get("delivered_sim_date"),
                "detail": nudge.get("reviewer") or ""})
    for key, label in STAGES[2:]:
        d = first.get(key)
        out.append({"key": key, "label": label, "done": d is not None, "date": d[0] if d else None, "detail": d[1] if d else ""})
    return out


def status_table(nudge_rows: list[dict]) -> pd.DataFrame:
    """One row per nudge with the virtual date (MM.DD) of each stage (blank = not yet)."""
    recs = []
    for n in nudge_rows:
        st = {s["key"]: s for s in nudge_status(n)}
        row = {"넛지 · 고객": f"#{n['nudge_id']} {n.get('customer_name', '')}({n['customer_id']})",
               "유형": alerts.NUDGE_TYPES[alerts.nudge_type_of_nudge(n)].replace(" 기반", "")}
        for key, label in STAGES[1:]:
            s = st.get(key)
            row[label] = (s["date"][5:].replace("-", ".") if s["date"] else "✓") if s and s["done"] else ""
        recs.append(row)
    return pd.DataFrame(recs)


# ------------------------------------------------------------------ export (researcher settings → CSV)
def export_df() -> pd.DataFrame:
    """One row per event with the customer, the proposal it refers to and both dates (for CSV export)."""
    df = database.query_df(
        "SELECT r.response_id, r.customer_id, c.age, c.segment, c.marketing_consent, r.notification_id, r.nudge_id, r.rule_id, "
        "r.nudge_type, r.source_type, r.notification_category, r.occurred_sim_date, r.event_type, r.action, r.surface, "
        "r.sim_date, r.created_at, r.product_id, r.is_actual_enrollment, r.is_demo, r.detail, "
        "n.title AS notification_title, nu.trigger_type AS nudge_trigger, nu.campaign_id "
        "FROM customer_responses r LEFT JOIN customers c USING(customer_id) "
        "LEFT JOIN notifications n ON n.notification_id=r.notification_id LEFT JOIN nudges nu ON nu.nudge_id=r.nudge_id "
        "ORDER BY r.response_id")
    if not df.empty:
        df.insert(df.columns.get_loc("action") + 1, "action_label", df["action"].map(ALL_ACTIONS))
        df.insert(df.columns.get_loc("event_type") + 1, "event_label", df["event_type"].map(EVENT_TYPES))
        df.insert(df.columns.get_loc("nudge_type") + 1, "nudge_type_label", df["nudge_type"].map(alerts.NUDGE_TYPES))
        df = df.rename(columns={"sim_date": "response_sim_date", "created_at": "response_created_at"})
    return df
