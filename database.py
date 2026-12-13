"""SQLite storage shared by the staff screen, the customer screen and the analytics screen.

One local file (data/kb_ai_suite.db) keeps customers, products, alert rules, nudges, notifications
and customer responses, so that an action on one screen is visible on the others.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterable

import pandas as pd

from core import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    name TEXT, age INTEGER, gender TEXT, occupation TEXT, region TEXT, segment TEXT,
    monthly_income INTEGER, risk_profile TEXT, marketing_consent INTEGER,
    preferred_channel TEXT, preferred_term INTEGER, salary_transfer INTEGER,
    customer_since INTEGER, persona TEXT, evidence_type TEXT DEFAULT 'SYNTHETIC'
);
CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY, customer_id TEXT, account_type TEXT, product_id TEXT,
    product_name TEXT, balance INTEGER, interest_rate REAL, term_months INTEGER,
    open_date TEXT, maturity_date TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS monthly_cashflows (
    customer_id TEXT, month TEXT, inflow INTEGER, outflow INTEGER, end_balance INTEGER,
    PRIMARY KEY (customer_id, month)
);
CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY, product_name TEXT, product_type TEXT, join_way TEXT,
    join_member TEXT, min_amount INTEGER, max_amount INTEGER, min_age INTEGER, max_age INTEGER,
    preferential_conditions TEXT, description TEXT, rate_beta REAL,
    evidence_type TEXT, source TEXT
);
CREATE TABLE IF NOT EXISTS product_rates (
    product_id TEXT, term_months INTEGER, base_rate REAL,
    PRIMARY KEY (product_id, term_months)
);
CREATE TABLE IF NOT EXISTS sim_state (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS watchlist (
    customer_id TEXT, product_id TEXT, created_at TEXT, sim_date TEXT,
    PRIMARY KEY (customer_id, product_id)
);
CREATE TABLE IF NOT EXISTS alert_rules (
    rule_id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, product_id TEXT,
    term_months INTEGER, threshold_rate REAL, status TEXT, source TEXT, request_text TEXT,
    created_at TEXT, created_sim_date TEXT, triggered_at TEXT, triggered_sim_date TEXT,
    triggered_rate REAL, triggered_product_id TEXT
);
CREATE TABLE IF NOT EXISTS notifications (
    notification_id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, category TEXT,
    title TEXT, body TEXT, related_id INTEGER, product_id TEXT, created_at TEXT,
    sim_date TEXT, is_read INTEGER DEFAULT 0, generator TEXT
);
CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, objective TEXT,
    criteria_json TEXT, holdout_ratio REAL, random_seed INTEGER, score_method TEXT,
    created_at TEXT, created_sim_date TEXT, created_by TEXT
);
CREATE TABLE IF NOT EXISTS campaign_assignments (
    campaign_id INTEGER, customer_id TEXT, group_label TEXT, nudge_id INTEGER,
    score REAL, PRIMARY KEY (campaign_id, customer_id)
);
CREATE TABLE IF NOT EXISTS nudges (
    nudge_id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, campaign_id INTEGER,
    product_id TEXT, term_months INTEGER, amount INTEGER, applied_rate REAL,
    trigger_type TEXT, trigger_key TEXT, reasons_json TEXT, message TEXT, tone TEXT,
    generator TEXT, is_llm INTEGER, compliance_json TEXT, status TEXT, created_by TEXT,
    created_at TEXT, created_sim_date TEXT, reviewer TEXT, review_note TEXT,
    reviewed_at TEXT, delivered_at TEXT, delivered_sim_date TEXT, score REAL, score_method TEXT
);
CREATE TABLE IF NOT EXISTS nudge_responses (
    response_id INTEGER PRIMARY KEY AUTOINCREMENT, nudge_id INTEGER, customer_id TEXT,
    action TEXT, detail TEXT, created_at TEXT, sim_date TEXT
);
CREATE TABLE IF NOT EXISTS chat_messages (
    message_id INTEGER PRIMARY KEY AUTOINCREMENT, channel TEXT, session_key TEXT,
    customer_id TEXT, role TEXT, content TEXT, provider TEXT, model TEXT, is_demo INTEGER,
    intent TEXT, feedback INTEGER, created_at TEXT
);
CREATE TABLE IF NOT EXISTS documents (
    doc_id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT, uploaded_at TEXT,
    char_count INTEGER, text TEXT, summary TEXT, summary_method TEXT
);
CREATE TABLE IF NOT EXISTS audit_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT, actor TEXT, action TEXT, target TEXT,
    detail TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS customer_preferences (
    customer_id TEXT PRIMARY KEY, preferred_term INTEGER, planned_use_amount INTEGER,
    planned_use_months INTEGER, nudge_opt_out INTEGER DEFAULT 0, note TEXT, source TEXT,
    updated_at TEXT, updated_sim_date TEXT
);
CREATE TABLE IF NOT EXISTS customer_responses (
    response_id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, notification_id INTEGER,
    nudge_id INTEGER, rule_id INTEGER, source_type TEXT, notification_category TEXT, action TEXT,
    product_id TEXT, detail TEXT, is_actual_enrollment INTEGER DEFAULT 0, created_at TEXT, sim_date TEXT
);
CREATE TABLE IF NOT EXISTS assumptions (
    assumption_id TEXT PRIMARY KEY, category TEXT, name TEXT, value REAL, unit TEXT,
    evidence_type TEXT, source TEXT, note TEXT, status TEXT, required INTEGER, updated_at TEXT
);
"""

# Tables filled from data/seed (synthetic master data)
MASTER_TABLES = ["customers", "accounts", "monthly_cashflows", "products", "product_rates"]
# Tables filled while the demo is used (cleared by "시연 기록 초기화")
ACTIVITY_TABLES = [
    "watchlist", "alert_rules", "notifications", "campaigns", "campaign_assignments",
    "nudges", "nudge_responses", "chat_messages", "documents", "audit_log",
    "customer_preferences", "customer_responses",
]

# Columns added in version 2. Existing databases (version 1) are upgraded in place on start-up;
# no data is deleted.
MIGRATION_COLUMNS = {
    "alert_rules": [("rule_type", "TEXT DEFAULT 'rate'"), ("params_json", "TEXT"), ("baseline_rate", "REAL"),
                    ("trigger_count", "INTEGER DEFAULT 0"), ("last_triggered_sim_date", "TEXT")],
    "notifications": [("dedupe_key", "TEXT"), ("source_type", "TEXT")],
    # version 3: nudge event logging (impression/open/click/engagement/conversion intent/dismissal)
    "customer_responses": [("event_type", "TEXT"), ("nudge_type", "TEXT"), ("surface", "TEXT"),
                           ("occurred_sim_date", "TEXT"), ("dedupe_key", "TEXT"), ("is_demo", "INTEGER DEFAULT 1")],
    # version 3: watched products are monitored for rate changes
    "watchlist": [("baseline_rate", "REAL"), ("term_months", "INTEGER"), ("last_notified_sim_date", "TEXT")],
}

# event type of each stored action (version 3); used to back-fill rows written by version 2
ACTION_EVENT_TYPES = {
    "impression": "impression", "opened": "open", "detail": "click", "compare": "click", "ask_ai": "engagement",
    "chat_followup": "engagement", "apply_intent": "conversion_intent", "declined": "dismissal", "alert_off": "dismissal",
    "watchlist": "other", "snooze": "other",
}


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def get_conn():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def execute(sql: str, params: Iterable[Any] = ()) -> int:
    """Run a write statement and return lastrowid."""
    with get_conn() as conn:
        cur = conn.execute(sql, tuple(params))
        return cur.lastrowid


def executemany(sql: str, rows: Iterable[Iterable[Any]]) -> None:
    with get_conn() as conn:
        conn.executemany(sql, [tuple(r) for r in rows])


def query_df(sql: str, params: Iterable[Any] = ()) -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql_query(sql, conn, params=tuple(params))


def query_one(sql: str, params: Iterable[Any] = ()) -> dict | None:
    with get_conn() as conn:
        row = conn.execute(sql, tuple(params)).fetchone()
        return dict(row) if row else None


def query_all(sql: str, params: Iterable[Any] = ()) -> list[dict]:
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()]


def scalar(sql: str, params: Iterable[Any] = (), default: Any = 0) -> Any:
    with get_conn() as conn:
        row = conn.execute(sql, tuple(params)).fetchone()
        return row[0] if row and row[0] is not None else default


def log_event(actor: str, action: str, target: str = "", detail: Any = "") -> None:
    if not isinstance(detail, str):
        detail = json.dumps(detail, ensure_ascii=False, default=str)
    execute(
        "INSERT INTO audit_log (actor, action, target, detail, created_at) VALUES (?,?,?,?,?)",
        (actor, action, target, detail, now_str()),
    )


# --------------------------------------------------------------------------- setup
def _create_schema() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)
    migrate()


def table_columns(table: str) -> list[str]:
    with get_conn() as conn:
        return [r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def migrate() -> list[str]:
    """Add version-2/3 columns to an existing database and back-fill defaults. Returns the columns added."""
    added = []
    with get_conn() as conn:
        for table, cols in MIGRATION_COLUMNS.items():
            existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            for name, decl in cols:
                if name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
                    added.append(f"{table}.{name}")
        conn.execute("UPDATE alert_rules SET rule_type='rate' WHERE rule_type IS NULL")
        conn.execute("UPDATE notifications SET source_type='bank_nudge' WHERE source_type IS NULL AND category='nudge'")
        conn.execute("UPDATE notifications SET source_type='customer_request' WHERE source_type IS NULL AND category<>'nudge'")
        # version 3 back-fill (rows written by version 2)
        for action, event in ACTION_EVENT_TYPES.items():
            conn.execute("UPDATE customer_responses SET event_type=? WHERE event_type IS NULL AND action=?", (event, action))
        conn.execute("UPDATE customer_responses SET occurred_sim_date=(SELECT n.sim_date FROM notifications n "
                     "WHERE n.notification_id=customer_responses.notification_id) WHERE occurred_sim_date IS NULL AND notification_id IS NOT NULL")
        conn.execute(
            "UPDATE customer_responses SET nudge_type=(SELECT CASE WHEN n.category='nudge' THEN "
            "(CASE WHEN nu.created_by='자동 탐지 엔진' THEN (CASE WHEN nu.trigger_type IN ('maturity','matured') THEN 'maturity' "
            "ELSE 'idle_funds' END) ELSE 'staff_initiated' END) WHEN n.category='maturity_alert' THEN 'maturity' ELSE 'rate_change' END "
            "FROM notifications n LEFT JOIN nudges nu ON nu.nudge_id=n.related_id AND n.category='nudge' "
            "WHERE n.notification_id=customer_responses.notification_id) WHERE nudge_type IS NULL AND notification_id IS NOT NULL")
        conn.execute("UPDATE customer_responses SET is_demo=1 WHERE is_demo IS NULL")
        # refreshes or reruns must not store the same event twice
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_customer_responses_dedupe ON customer_responses(dedupe_key) "
                     "WHERE dedupe_key IS NOT NULL")
    return added


def _seed_files_exist() -> bool:
    return all((config.SEED_DIR / f"{t}.csv").exists() for t in MASTER_TABLES)


def load_master_data_from_seed() -> None:
    """(Re)load synthetic master data from data/seed/*.csv into SQLite."""
    with get_conn() as conn:
        for table in MASTER_TABLES:
            df = pd.read_csv(config.SEED_DIR / f"{table}.csv", encoding="utf-8-sig", dtype={"month": str})
            conn.execute(f"DELETE FROM {table}")
            df.to_sql(table, conn, if_exists="append", index=False)


def is_initialized() -> bool:
    try:
        return scalar("SELECT COUNT(*) FROM customers") > 0 and scalar("SELECT COUNT(*) FROM products") > 0
    except sqlite3.OperationalError:
        return False


def init_db(force_regenerate: bool = False, seed: int | None = None) -> None:
    """Create tables and load synthetic data if the database is empty.

    Safe to call on every page load: it does nothing when the DB is already populated.
    """
    _create_schema()
    if force_regenerate or not _seed_files_exist():
        from data_gen.synthetic import generate_all

        generate_all(seed=seed or config.RANDOM_SEED, out_dir=config.SEED_DIR)
    if force_regenerate or not is_initialized():
        load_master_data_from_seed()
        reset_activity()
    from analytics.assumptions import ensure_assumption_registry

    ensure_assumption_registry()


def reset_activity() -> None:
    """Clear everything produced while using the demo and reset the simulation clock."""
    with get_conn() as conn:
        for table in ACTIVITY_TABLES:
            conn.execute(f"DELETE FROM {table}")
        conn.execute("DELETE FROM sim_state")
        conn.execute("DELETE FROM sqlite_sequence") if _has_sequence(conn) else None


def _has_sequence(conn: sqlite3.Connection) -> bool:
    row = conn.execute("SELECT name FROM sqlite_master WHERE name='sqlite_sequence'").fetchone()
    return row is not None


def get_state(key: str, default: Any = None) -> Any:
    row = query_one("SELECT value FROM sim_state WHERE key=?", (key,))
    if row is None:
        return default
    return json.loads(row["value"])


def set_state(key: str, value: Any) -> None:
    execute(
        "INSERT INTO sim_state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, json.dumps(value, ensure_ascii=False, default=str)),
    )
