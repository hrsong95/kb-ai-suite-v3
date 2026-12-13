"""Customer preferences shared by the staff and customer screens.

A customer can tell the assistant (or set in the app) a preferred deposit term and a spending plan,
e.g. "3개월 뒤에 1,000만 원 쓸 예정이에요". The recommendation engine reads these values, so the staff
screen and the customer screen always show the same, up-to-date recommendation.
"""
from __future__ import annotations

from core import config, database
from services import simulation

FIELDS = ("preferred_term", "planned_use_amount", "planned_use_months", "nudge_opt_out", "note")


def get(customer_id: str) -> dict:
    """Effective preferences: saved values, falling back to the customer master data."""
    cust = database.query_one("SELECT preferred_term FROM customers WHERE customer_id=?", (customer_id,)) or {}
    row = database.query_one("SELECT * FROM customer_preferences WHERE customer_id=?", (customer_id,)) or {}
    term = row.get("preferred_term") or cust.get("preferred_term") or 12
    return {
        "preferred_term": int(term),
        "preferred_term_source": "고객 설정" if row.get("preferred_term") else "고객 기본정보",
        "planned_use_amount": int(row["planned_use_amount"]) if row.get("planned_use_amount") else 0,
        "planned_use_months": int(row["planned_use_months"]) if row.get("planned_use_months") else 0,
        "nudge_opt_out": bool(row.get("nudge_opt_out") or 0),
        "note": row.get("note") or "",
        "updated_at": row.get("updated_at"),
        "updated_sim_date": row.get("updated_sim_date"),
        "has_saved": bool(row),
    }


def update(customer_id: str, source: str = "customer_app", **values) -> dict:
    """Upsert one or more preference fields. Pass None to leave a field unchanged, 0 to clear a plan."""
    values = {k: v for k, v in values.items() if k in FIELDS and v is not None}
    if "preferred_term" in values:
        term = int(values["preferred_term"])
        if term not in config.DEPOSIT_TERMS:
            raise ValueError(f"예치기간은 {', '.join(map(str, config.DEPOSIT_TERMS))}개월 중에서 선택할 수 있어요.")
        values["preferred_term"] = term
    if "planned_use_amount" in values and int(values["planned_use_amount"]) < 0:
        raise ValueError("예정 사용 금액은 0원 이상이어야 해요.")
    if "planned_use_months" in values and not (0 <= int(values["planned_use_months"]) <= 60):
        raise ValueError("사용 예정 시점은 0~60개월 사이로 입력해 주세요.")
    current = database.query_one("SELECT * FROM customer_preferences WHERE customer_id=?", (customer_id,))
    now, sim_d = database.now_str(), simulation.sim_date().isoformat()
    if current is None:
        cols = ["customer_id", *values.keys(), "source", "updated_at", "updated_sim_date"]
        database.execute(f"INSERT INTO customer_preferences ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                         (customer_id, *values.values(), source, now, sim_d))
    elif values:
        sets = ", ".join(f"{k}=?" for k in values)
        database.execute(f"UPDATE customer_preferences SET {sets}, source=?, updated_at=?, updated_sim_date=? WHERE customer_id=?",
                         (*values.values(), source, now, sim_d, customer_id))
    database.log_event(customer_id, "고객 선호·자금계획 변경", f"customer:{customer_id}", {**values, "source": source})
    return get(customer_id)


def clear_plan(customer_id: str) -> dict:
    return update(customer_id, planned_use_amount=0, planned_use_months=0)


def describe(prefs: dict) -> str:
    parts = [f"선호 예치기간 {prefs['preferred_term']}개월 ({prefs['preferred_term_source']})"]
    if prefs["planned_use_amount"]:
        parts.append(f"{prefs['planned_use_months']}개월 후 {prefs['planned_use_amount']:,}원 사용 예정")
    if prefs["nudge_opt_out"]:
        parts.append("은행 맞춤 제안 받지 않음")
    return " · ".join(parts)
