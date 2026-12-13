"""Customer-requested monitoring (continuous, on the VIRTUAL clock) and the shared notification inbox.

Rule types the customer can ask for:
    rate            "12개월 정기예금 금리가 3.3%를 넘으면 알려줘"        (product base rate >= threshold)
    maturity        "내 정기예금이 만기되기 일주일 전에 알려줘"          (N days before each deposit matures)
    better_product  "나에게 더 적합한 예금상품이 나오면 알려줘"          (best applied rate for this customer
                                                                         improves by >= 0.10%p)
Every time the virtual clock moves, active rules are checked against simulated rates/dates and a
notification is written to the customer's in-app inbox when a condition is met. Each notification has a
dedupe key, so the same condition never produces the same alert twice. No real message is sent and this is
not real-time monitoring.

Customer-requested alerts (source_type='customer_request') are kept apart from bank-initiated marketing
nudges (source_type='bank_nudge'), which need marketing consent and staff approval (services/nudges.py).
"""
from __future__ import annotations

import json

from core import config, database
from core.utils import parse_rate, parse_term_months
from services import customer_analysis, products, simulation

MIN_THRESHOLD, MAX_THRESHOLD = 0.5, 10.0
RULE_TYPES = {"rate": "금리 조건 알림", "maturity": "만기 사전 알림", "better_product": "더 유리한 상품 알림"}
CATEGORY_LABELS = {"rate_alert": "금리 알림", "maturity_alert": "만기 알림", "better_product": "더 유리한 상품 알림",
                   "watch_rate": "관심상품 금리 변동", "nudge": "맞춤 제안"}
# The four personalised nudge types of version 3 (stored with every response event)
NUDGE_TYPES = {"idle_funds": "여유자금 기반", "maturity": "예금 만기 기반", "rate_change": "금리 변화 기반",
               "staff_initiated": "직원 주도형"}
AUTO_CREATOR = "자동 탐지 엔진"
SOURCE_LABELS = {"customer_request": "내가 요청한 알림", "bank_nudge": "은행 맞춤 제안 (직원 검토 완료)"}


# ------------------------------------------------------------------ notifications (shared inbox)
def notify(customer_id: str, category: str, title: str, body: str, related_id: int | None = None,
           product_id: str | None = None, dedupe_key: str | None = None, generator: str = "",
           source_type: str = "customer_request", sim_date: str | None = None) -> int | None:
    """Write one in-app notification. Returns None (and writes nothing) if the dedupe key was already used."""
    if dedupe_key and database.scalar(
            "SELECT COUNT(*) FROM notifications WHERE customer_id=? AND dedupe_key=?", (customer_id, dedupe_key)) > 0:
        return None
    return database.execute(
        "INSERT INTO notifications (customer_id, category, title, body, related_id, product_id, created_at, sim_date, "
        "generator, dedupe_key, source_type) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (customer_id, category, title, body, related_id, product_id, database.now_str(),
         sim_date or simulation.sim_date().isoformat(), generator, dedupe_key, source_type),
    )


def nudge_type_of_nudge(nudge: dict | None) -> str:
    """Bank nudges: drafts found by the weekly scan are 'idle_funds' / 'maturity'; drafts made by staff are 'staff_initiated'."""
    if nudge and nudge.get("created_by") == AUTO_CREATOR:
        return "maturity" if nudge.get("trigger_type") in ("maturity", "matured") else "idle_funds"
    return "staff_initiated"


def nudge_type(notification: dict) -> str:
    """Nudge type of a notification: bank nudge → by origin; customer alerts → maturity or rate change."""
    if notification["category"] == "nudge":
        nu = database.query_one("SELECT trigger_type, created_by FROM nudges WHERE nudge_id=?", (notification["related_id"],))
        return nudge_type_of_nudge(nu)
    return "maturity" if notification["category"] == "maturity_alert" else "rate_change"


def notifications(customer_id: str, source_type: str | None = None) -> list[dict]:
    sql, params = "SELECT * FROM notifications WHERE customer_id=?", [customer_id]
    if source_type:
        sql += " AND source_type=?"
        params.append(source_type)
    return database.query_all(sql + " ORDER BY notification_id DESC", params)


def get_notification(notification_id: int) -> dict | None:
    return database.query_one("SELECT * FROM notifications WHERE notification_id=?", (notification_id,))


def unread_count(customer_id: str) -> int:
    return int(database.scalar("SELECT COUNT(*) FROM notifications WHERE customer_id=? AND is_read=0", (customer_id,)))


def mark_read(notification_id: int) -> None:
    database.execute("UPDATE notifications SET is_read=1 WHERE notification_id=?", (notification_id,))


def mark_all_read(customer_id: str) -> None:
    database.execute("UPDATE notifications SET is_read=1 WHERE customer_id=?", (customer_id,))


# ------------------------------------------------------------------ parsing
def parse_alert_request(text: str) -> dict:
    """Extract threshold / term / product from a natural-language rate-alert request."""
    threshold = parse_rate(text)
    term = parse_term_months(text)
    product_id = None
    for p in products.list_products().to_dict("records"):
        short = p["product_name"].replace("(가상)", "").strip()
        if short and short in text:
            product_id = p["product_id"]
            break
    return {"threshold": threshold, "term_months": term, "product_id": product_id}


def parse_days_before(text: str) -> int:
    """'일주일 전' -> 7, '3일 전' -> 3, '한 달 전' -> 30, '2주 전' -> 14; default 7."""
    import re

    t = text.replace(" ", "")
    if "일주일" in t or "1주" in t:
        return 7
    m = re.search(r"(\d+)주", t)
    if m:
        return int(m.group(1)) * 7
    if "한달" in t or "1달" in t or "1개월" in t:
        return 30
    m = re.search(r"(\d+)일", t)
    if m:
        return int(m.group(1))
    return config.DEFAULT_MATURITY_ALERT_DAYS


# ------------------------------------------------------------------ rule registry
def _active_duplicate(customer_id: str, rule_type: str, term_months: int | None, product_id: str | None,
                      threshold: float | None = None, params: dict | None = None) -> dict | None:
    for r in database.query_all("SELECT * FROM alert_rules WHERE customer_id=? AND status='active' AND rule_type=?",
                                (customer_id, rule_type)):
        if rule_type == "rate":
            if int(r["term_months"]) == int(term_months) and (r["product_id"] or None) == (product_id or None) \
                    and abs(float(r["threshold_rate"]) - float(threshold)) < 1e-9:
                return r
        elif rule_type == "maturity":
            if json.loads(r["params_json"] or "{}").get("days_before") == (params or {}).get("days_before"):
                return r
        elif rule_type == "better_product":
            if int(r["term_months"] or 0) == int(term_months or 0):
                return r
    return None


def _insert_rule(customer_id: str, rule_type: str, source: str, request_text: str, term_months: int | None = None,
                 product_id: str | None = None, threshold: float | None = None, params: dict | None = None,
                 baseline: float | None = None) -> int:
    rule_id = database.execute(
        "INSERT INTO alert_rules (customer_id, product_id, term_months, threshold_rate, status, source, request_text, "
        "created_at, created_sim_date, rule_type, params_json, baseline_rate, trigger_count) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0)",
        (customer_id, product_id, term_months, threshold, "active", source, request_text, database.now_str(),
         simulation.sim_date().isoformat(), rule_type, json.dumps(params or {}, ensure_ascii=False), baseline),
    )
    database.log_event(customer_id, f"{RULE_TYPES[rule_type]} 등록", f"rule:{rule_id}",
                       {"term": term_months, "product": product_id, "threshold": threshold, "params": params, "baseline": baseline})
    return rule_id


def register_rate_alert(customer_id: str, threshold: float, term_months: int = 12, product_id: str | None = None,
                        source: str = "form", request_text: str = "") -> dict:
    if threshold is None or not (MIN_THRESHOLD <= float(threshold) <= MAX_THRESHOLD):
        raise ValueError(f"알림 기준 금리는 {MIN_THRESHOLD}%~{MAX_THRESHOLD}% 사이로 입력해 주세요.")
    dup = _active_duplicate(customer_id, "rate", term_months, product_id, threshold)
    if dup:
        return {"rule_id": dup["rule_id"], "duplicate": True}
    rid = _insert_rule(customer_id, "rate", source, request_text, int(term_months), product_id, float(threshold))
    return {"rule_id": rid, "duplicate": False}


def create_rule(customer_id: str, threshold: float, term_months: int = 12, product_id: str | None = None,
                source: str = "form", request_text: str = "") -> int:
    """Backward-compatible wrapper: returns the rule id (the existing one for an identical active rule)."""
    return register_rate_alert(customer_id, threshold, term_months, product_id, source, request_text)["rule_id"]


def register_maturity_alert(customer_id: str, days_before: int = config.DEFAULT_MATURITY_ALERT_DAYS,
                            source: str = "chat", request_text: str = "") -> dict:
    if not (1 <= int(days_before) <= 60):
        raise ValueError("만기 알림은 1일~60일 전 사이로 설정할 수 있어요.")
    fs = customer_analysis.financial_summary(customer_id, simulation.sim_date())
    deps = fs["maturing_deposits"]
    if not deps:
        raise ValueError("현재 보유 중인 정기예금이 없어 만기 알림을 설정할 수 없어요.")
    params = {"days_before": int(days_before), "account_ids": [d["account_id"] for d in deps]}
    dup = _active_duplicate(customer_id, "maturity", None, None, params=params)
    if dup:
        return {"rule_id": dup["rule_id"], "duplicate": True, "deposits": deps}
    rid = _insert_rule(customer_id, "maturity", source, request_text, params=params)
    return {"rule_id": rid, "duplicate": False, "deposits": deps}


def best_applied_for_customer(customer_id: str, term_months: int, step: int | None = None) -> dict | None:
    """Best rate this customer could actually get (eligible products, bonuses the customer meets)."""
    cust = customer_analysis.get_customer(customer_id)
    fs = customer_analysis.financial_summary(customer_id, simulation.sim_date(step))
    amount = customer_analysis.reference_amount(fs)
    cmp = products.compare_for_customer(cust, amount, term_months, {"has_deposit_history": fs["has_deposit_history"]}, step)
    elig = cmp[cmp["_eligible"]] if not cmp.empty else cmp
    if elig.empty:
        return None
    b = elig.iloc[0]
    return {"product_id": b["product_id"], "product_name": b["상품명"], "applied_rate": float(b["예상 적용금리(%)"]),
            "base_rate": float(b["기본금리(%)"]), "amount": amount}


def register_better_product_alert(customer_id: str, term_months: int | None = None,
                                  min_improvement: float = config.BETTER_PRODUCT_MIN_IMPROVEMENT,
                                  source: str = "chat", request_text: str = "") -> dict:
    from services import preferences

    term = int(term_months or preferences.get(customer_id)["preferred_term"])
    dup = _active_duplicate(customer_id, "better_product", term, None)
    if dup:
        return {"rule_id": dup["rule_id"], "duplicate": True, "baseline": dup["baseline_rate"], "term_months": term}
    best = best_applied_for_customer(customer_id, term)
    baseline = best["applied_rate"] if best else 0.0
    params = {"min_improvement": float(min_improvement), "baseline_product": best["product_name"] if best else None}
    rid = _insert_rule(customer_id, "better_product", source, request_text, term, None, None, params, baseline)
    return {"rule_id": rid, "duplicate": False, "baseline": baseline, "term_months": term, "best": best}


def cancel_rule(rule_id: int, customer_id: str | None = None) -> bool:
    sql, params = "UPDATE alert_rules SET status='cancelled' WHERE rule_id=? AND status='active'", [rule_id]
    if customer_id:  # customers may only cancel their own rules
        sql += " AND customer_id=?"
        params.append(customer_id)
    before = database.scalar("SELECT COUNT(*) FROM alert_rules WHERE rule_id=? AND status='active'", (rule_id,))
    database.execute(sql, params)
    after = database.scalar("SELECT COUNT(*) FROM alert_rules WHERE rule_id=? AND status='active'", (rule_id,))
    if before and not after:
        database.log_event(customer_id or "system", "알림 조건 해제", f"rule:{rule_id}")
        return True
    return False


def list_rules(customer_id: str | None = None, status: str | None = None) -> list[dict]:
    sql, params = "SELECT * FROM alert_rules WHERE 1=1", []
    if customer_id:
        sql += " AND customer_id=?"
        params.append(customer_id)
    if status:
        sql += " AND status=?"
        params.append(status)
    rows = database.query_all(sql + " ORDER BY rule_id DESC", params)
    for r in rows:
        r["rule_type"] = r.get("rule_type") or "rate"
        r["params"] = json.loads(r.get("params_json") or "{}")
    return rows


def customers_with_active_alerts() -> set[str]:
    return {r["customer_id"] for r in database.query_all("SELECT DISTINCT customer_id FROM alert_rules WHERE status IN ('active','triggered')")}


def describe_rule(rule: dict) -> str:
    rtype = rule.get("rule_type") or "rate"
    params = rule.get("params") or json.loads(rule.get("params_json") or "{}")
    if rtype == "maturity":
        return f"보유 정기예금 만기 {params.get('days_before', 7)}일 전 알림"
    if rtype == "better_product":
        imp = params.get("min_improvement", config.BETTER_PRODUCT_MIN_IMPROVEMENT)
        return (f"{rule['term_months']}개월 기준 더 유리한 상품 알림 (가입 가능 상품의 예상 적용금리가 "
                f"{float(rule['baseline_rate'] or 0):.2f}%보다 {imp:.2f}%p 이상 높아지면)")
    target = products.get_product(rule["product_id"])["product_name"] if rule.get("product_id") else "가입 가능한 정기예금 상품 중 최고"
    return f"{target} · {rule['term_months']}개월 기본금리 {float(rule['threshold_rate']):.2f}% 이상"


def status_label(rule: dict) -> str:
    if rule["status"] == "active":
        return "모니터링 중" + (f" (알림 {rule['trigger_count']}회)" if rule.get("trigger_count") else "") \
            if (rule.get("rule_type") or "rate") == "better_product" else "대기 중"
    return {"triggered": "조건 충족·알림 완료", "cancelled": "해제"}.get(rule["status"], rule["status"])


# ------------------------------------------------------------------ evaluation on the virtual clock
def _rate_message(rule: dict, product_name: str, rate: float, step: int) -> tuple[str, str]:
    cust = customer_analysis.get_customer(rule["customer_id"])
    fs = customer_analysis.financial_summary(rule["customer_id"], simulation.sim_date(step))
    amount = customer_analysis.reference_amount(fs)
    interest = products.calc_interest(amount, rate, rule["term_months"])
    title = f"요청하신 금리 조건이 충족되었어요 ({rule['term_months']}개월 {rate:.2f}%)"
    body = (
        f"{cust['name']} 고객님이 설정한 조건 '{describe_rule(rule)}'이 충족되었습니다.\n\n"
        f"- 현재 {product_name} {rule['term_months']}개월 기본금리: 연 {rate:.2f}% (시뮬레이션 {step}주차)\n"
        f"- {amount:,}원 예치 시 세후 예상이자: 약 {interest['after_tax_interest']:,}원 (우대금리 제외, 단리)\n"
        "- 고객님의 연령·예치 가능 금액 기준으로 가입 가능한 상품만 비교했습니다.\n\n"
        "금리는 변동될 수 있으며, 가입 여부는 고객님께서 직접 결정하시면 됩니다."
    )
    return title, body


def _eval_rate(rule: dict, step: int, sim_d: str) -> list[dict]:
    best = products.best_rate(int(rule["term_months"]), step, rule.get("product_id"), rule["customer_id"])
    if not best:
        return []
    pid, pname, rate = best
    if rate + 1e-9 < float(rule["threshold_rate"]):
        return []
    title, body = _rate_message(rule, pname, rate, step)
    nid = notify(rule["customer_id"], "rate_alert", title, body, rule["rule_id"], pid, f"rate:{rule['rule_id']}",
                 "규칙 기반 알림 템플릿", "customer_request", sim_d)
    database.execute(
        "UPDATE alert_rules SET status='triggered', triggered_at=?, triggered_sim_date=?, triggered_rate=?, triggered_product_id=?, "
        "trigger_count=COALESCE(trigger_count,0)+1, last_triggered_sim_date=? WHERE rule_id=?",
        (database.now_str(), sim_d, rate, pid, sim_d, rule["rule_id"]))
    if nid is None:
        return []
    return [{"type": "rate_alert", "customer_id": rule["customer_id"], "rule_id": rule["rule_id"], "notification_id": nid,
             "rate": rate, "product_name": pname, "sim_date": sim_d}]


def _eval_maturity(rule: dict, step: int, sim_d: str) -> list[dict]:
    params = json.loads(rule.get("params_json") or "{}")
    days_before = int(params.get("days_before", config.DEFAULT_MATURITY_ALERT_DAYS))
    account_ids = set(params.get("account_ids", []))
    fs = customer_analysis.financial_summary(rule["customer_id"], simulation.sim_date(step))
    events = []
    for d in fs["maturing_deposits"]:
        if account_ids and d["account_id"] not in account_ids:
            continue
        if 0 <= d["days_to_maturity"] <= days_before:
            best = best_applied_for_customer(rule["customer_id"], int(d["term_months"] or 12), step)
            extra = (f"\n- 참고: 현재 가입 가능한 {int(d['term_months'] or 12)}개월 상품 중 예상 적용금리가 가장 높은 상품은 "
                     f"{best['product_name']} 연 {best['applied_rate']:.2f}%예요 (시뮬레이션 금리).") if best else ""
            body = (f"보유하신 {d['product_name']} {int(d['balance']):,}원이 {d['maturity_date']}에 만기돼요 (D-{d['days_to_maturity']}).\n\n"
                    f"- 만기 자금은 재예치하거나 다른 상품과 비교해 보실 수 있어요.{extra}\n\n"
                    "요청하신 만기 사전 알림입니다. 가입·재예치 여부는 고객님께서 직접 결정하시면 됩니다.")
            nid = notify(rule["customer_id"], "maturity_alert", f"정기예금 만기 D-{d['days_to_maturity']} 안내", body,
                         rule["rule_id"], None, f"maturity:{rule['rule_id']}:{d['account_id']}", "규칙 기반 알림 템플릿",
                         "customer_request", sim_d)
            if nid:
                database.execute("UPDATE alert_rules SET trigger_count=COALESCE(trigger_count,0)+1, last_triggered_sim_date=? "
                                 "WHERE rule_id=?", (sim_d, rule["rule_id"]))
                events.append({"type": "maturity_alert", "customer_id": rule["customer_id"], "rule_id": rule["rule_id"],
                               "notification_id": nid, "account_id": d["account_id"], "sim_date": sim_d})
    # the rule is complete once every registered deposit has been notified (or has already matured)
    done = all(
        database.scalar("SELECT COUNT(*) FROM notifications WHERE dedupe_key=?", (f"maturity:{rule['rule_id']}:{a}",)) > 0
        or a not in {d["account_id"] for d in fs["maturing_deposits"]}
        for a in account_ids) if account_ids else False
    if done:
        database.execute("UPDATE alert_rules SET status='triggered', triggered_at=?, triggered_sim_date=? WHERE rule_id=?",
                         (database.now_str(), sim_d, rule["rule_id"]))
    return events


def _eval_better(rule: dict, step: int, sim_d: str) -> list[dict]:
    params = json.loads(rule.get("params_json") or "{}")
    imp = float(params.get("min_improvement", config.BETTER_PRODUCT_MIN_IMPROVEMENT))
    baseline = float(rule.get("baseline_rate") or 0)
    best = best_applied_for_customer(rule["customer_id"], int(rule["term_months"]), step)
    if not best or best["applied_rate"] + 1e-9 < baseline + imp:
        return []
    calc = products.calc_interest(best["amount"], best["applied_rate"], int(rule["term_months"]))
    body = (f"고객님이 가입할 수 있는 {rule['term_months']}개월 정기예금 중 {best['product_name']}의 예상 적용금리가 "
            f"연 {best['applied_rate']:.2f}%로, 알림 기준(연 {baseline:.2f}%)보다 {best['applied_rate'] - baseline:.2f}%p 높아졌어요.\n\n"
            f"- {best['amount']:,}원 예치 시 세후 예상이자: 약 {calc['after_tax_interest']:,}원 (단리, 시뮬레이션 금리)\n"
            "- 고객님이 충족 가능한 우대조건과 가입 조건을 반영했어요.\n\n"
            "앞으로도 더 유리한 상품이 나오면 알려 드릴게요. 가입 여부는 고객님께서 직접 결정하시면 됩니다.")
    nid = notify(rule["customer_id"], "better_product", f"더 유리한 정기예금이 있어요 ({best['applied_rate']:.2f}%)", body,
                 rule["rule_id"], best["product_id"], f"better:{rule['rule_id']}:{best['product_id']}:{best['applied_rate']:.2f}",
                 "규칙 기반 알림 템플릿", "customer_request", sim_d)
    # continuous monitoring: the new best becomes the next baseline
    database.execute("UPDATE alert_rules SET baseline_rate=?, trigger_count=COALESCE(trigger_count,0)+1, last_triggered_sim_date=? "
                     "WHERE rule_id=?", (best["applied_rate"], sim_d, rule["rule_id"]))
    if nid is None:
        return []
    return [{"type": "better_product", "customer_id": rule["customer_id"], "rule_id": rule["rule_id"], "notification_id": nid,
             "rate": best["applied_rate"], "product_name": best["product_name"], "sim_date": sim_d}]


def watch_term(customer_id: str, product_id: str) -> int | None:
    """Term used to monitor a watched product: the customer's preferred term if offered, else 12 months, else the first term."""
    from services import preferences

    terms = products.product_terms(product_id)
    if not terms:
        return None
    pref = preferences.get(customer_id)["preferred_term"]
    return pref if pref in terms else (12 if 12 in terms else terms[0])


def _eval_watchlist(step: int, sim_d: str) -> list[dict]:
    """Watched products: notify when the base rate moved by WATCH_RATE_CHANGE_MIN or more since the last baseline."""
    events = []
    for w in database.query_all("SELECT * FROM watchlist"):
        cid, pid = w["customer_id"], w["product_id"]
        term = int(w["term_months"] or 0) or watch_term(cid, pid)
        rate = simulation.product_rate(pid, term, step) if term else None
        if rate is None:
            continue
        if w["baseline_rate"] is None:  # registered by version 2: start monitoring from now
            database.execute("UPDATE watchlist SET baseline_rate=?, term_months=? WHERE customer_id=? AND product_id=?",
                             (rate, term, cid, pid))
            continue
        delta = rate - float(w["baseline_rate"])
        if abs(delta) + 1e-9 < config.WATCH_RATE_CHANGE_MIN:
            continue
        p = products.get_product(pid)
        fs = customer_analysis.financial_summary(cid, simulation.sim_date(step))
        amount = customer_analysis.reference_amount(fs)
        calc = products.calc_interest(amount, rate, term)
        up = delta > 0
        body = (f"관심상품으로 등록하신 {p['product_name']} {term}개월 기본금리가 연 {float(w['baseline_rate']):.2f}%에서 "
                f"연 {rate:.2f}%로 {abs(delta):.2f}%p {'올랐' if up else '내렸'}어요.\n\n"
                f"- {amount:,}원 예치 시 세후 예상이자: 약 {calc['after_tax_interest']:,}원 (기본금리 기준, 단리, 시뮬레이션 금리)\n"
                f"- 관심상품 금리가 {config.WATCH_RATE_CHANGE_MIN:.2f}%p 이상 바뀌면 알려드려요 (가상 시뮬레이션, 실시간 아님).\n\n"
                "가입 여부는 고객님께서 직접 결정하시면 됩니다.")
        nid = notify(cid, "watch_rate", f"관심상품 금리가 {'올랐' if up else '내렸'}어요 ({term}개월 {rate:.2f}%)", body, None, pid,
                     f"watch:{pid}:{term}:{sim_d}:{rate:.2f}", "규칙 기반 알림 템플릿", "customer_request", sim_d)
        database.execute("UPDATE watchlist SET baseline_rate=?, term_months=?, last_notified_sim_date=? WHERE customer_id=? AND product_id=?",
                         (rate, term, sim_d, cid, pid))
        if nid:
            events.append({"type": "watch_rate", "customer_id": cid, "product_id": pid, "notification_id": nid, "rate": rate,
                           "delta": round(delta, 4), "sim_date": sim_d})
    return events


def evaluate_rules(step: int) -> list[dict]:
    """Check all active customer rules at a simulation step; notify when met (deduplicated)."""
    sim_d = simulation.sim_date(step).isoformat()
    events = []
    for rule in database.query_all("SELECT * FROM alert_rules WHERE status='active'"):
        rtype = rule.get("rule_type") or "rate"
        if rtype == "maturity":
            events += _eval_maturity(rule, step, sim_d)
        elif rtype == "better_product":
            events += _eval_better(rule, step, sim_d)
        else:
            events += _eval_rate(rule, step, sim_d)
    events += _eval_watchlist(step, sim_d)
    return events


def current_status_for_threshold(threshold: float, term_months: int, product_id: str | None = None,
                                 customer_id: str | None = None) -> tuple[bool, tuple | None]:
    best = products.best_rate(term_months, None, product_id, customer_id)
    return (best is not None and best[2] >= threshold, best)
