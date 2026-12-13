"""Synthetic (virtual) data generator.

Creates fictional customers, accounts, six months of cash flows, and fictional time-deposit
products. Nothing here describes a real person or a real KB product. Every row is tagged
evidence_type = SYNTHETIC ("시연용 가상 데이터").

Run directly to regenerate data/seed/*.csv:
    python -m data_gen.synthetic
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from core import config

SURNAMES = list("김이박최정강조윤장임한오서신권황안송류홍전고문양손배백허유남심노하곽성차주우구민진나지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용")
GIVEN_SYLLABLES = list("민서지현수준하윤도우예진성은영재아주원정호연경태유승혜동희상채소가나다라시온결빈율린찬규")

OCCUPATIONS = ["회사원", "공무원", "전문직", "자영업", "주부", "은퇴", "사회초년생", "프리랜서"]
REGIONS = ["서울", "경기", "인천", "부산", "대구", "대전", "광주", "울산", "강원", "충청", "전라", "경상", "제주"]
REGION_WEIGHTS = [0.22, 0.26, 0.06, 0.07, 0.05, 0.03, 0.03, 0.02, 0.03, 0.06, 0.06, 0.09, 0.02]
RISK_PROFILES = ["안정형", "안정추구형", "위험중립형", "적극투자형", "공격투자형"]

# Virtual market index at simulation start (%). Product base rate = index + spread + term premium.
TERM_PREMIUM = {1: -0.60, 3: -0.30, 6: -0.10, 12: 0.00, 24: -0.05, 36: -0.10}

# Fictional products. Field names follow the FSS "금융상품 한눈에" open-API layout where possible
# (fin_prdt_nm -> product_name, join_way, join_member, spcl_cnd -> preferential_conditions) so that
# real disclosure data can replace this table later.
PRODUCT_DEFS = [
    {
        "product_id": "DP01", "product_name": "디지털 정기예금(가상)", "join_way": "스마트폰, 인터넷",
        "join_member": "실명의 개인", "min_amount": 1_000_000, "max_amount": 0, "min_age": 0, "max_age": 200,
        "spread": 0.35, "rate_beta": 0.85, "terms": [1, 3, 6, 12, 24, 36],
        "conditions": [
            {"code": "marketing_consent", "name": "마케팅 정보 수신 동의", "bonus": 0.10},
            {"code": "salary_transfer", "name": "급여이체 실적 보유", "bonus": 0.20},
            {"code": "digital_join", "name": "비대면 채널 가입", "bonus": 0.10},
        ],
        "description": "비대면 전용 정기예금. 우대조건 충족 시 최대 연 0.40%p 우대 (가상 상품).",
    },
    {
        "product_id": "DP02", "product_name": "만기 재예치 우대예금(가상)", "join_way": "영업점, 스마트폰",
        "join_member": "실명의 개인", "min_amount": 5_000_000, "max_amount": 0, "min_age": 0, "max_age": 200,
        "spread": 0.25, "rate_beta": 0.80, "terms": [6, 12, 24, 36],
        "conditions": [
            {"code": "maturity_rollover", "name": "기존 정기예금 만기 자금 재예치", "bonus": 0.30},
            {"code": "marketing_consent", "name": "마케팅 정보 수신 동의", "bonus": 0.10},
        ],
        "description": "만기 도래 예금을 재예치하는 고객 우대 상품 (가상 상품).",
    },
    {
        "product_id": "DP03", "product_name": "청년 첫걸음 정기예금(가상)", "join_way": "스마트폰",
        "join_member": "만 19~34세 개인", "min_amount": 100_000, "max_amount": 30_000_000, "min_age": 19, "max_age": 34,
        "spread": 0.30, "rate_beta": 0.80, "terms": [6, 12, 24],
        "conditions": [
            {"code": "first_deposit", "name": "첫 정기예금 가입", "bonus": 0.30},
            {"code": "salary_transfer", "name": "급여이체 실적 보유", "bonus": 0.20},
            {"code": "digital_join", "name": "비대면 채널 가입", "bonus": 0.10},
        ],
        "description": "청년층 대상 정기예금. 가입한도 3천만 원 (가상 상품).",
    },
    {
        "product_id": "DP04", "product_name": "시니어 안심 정기예금(가상)", "join_way": "영업점, 스마트폰",
        "join_member": "만 60세 이상 개인", "min_amount": 1_000_000, "max_amount": 0, "min_age": 60, "max_age": 200,
        "spread": 0.30, "rate_beta": 0.75, "terms": [6, 12, 24, 36],
        "conditions": [
            {"code": "salary_transfer", "name": "연금·급여 이체 실적 보유", "bonus": 0.20},
            {"code": "marketing_consent", "name": "마케팅 정보 수신 동의", "bonus": 0.10},
        ],
        "description": "만 60세 이상 고객 대상 정기예금 (가상 상품).",
    },
    {
        "product_id": "DP05", "product_name": "목돈 플러스 정기예금(가상)", "join_way": "영업점, 인터넷, 스마트폰",
        "join_member": "실명의 개인", "min_amount": 50_000_000, "max_amount": 0, "min_age": 0, "max_age": 200,
        "spread": 0.45, "rate_beta": 0.90, "terms": [6, 12, 24, 36],
        "conditions": [
            {"code": "digital_join", "name": "비대면 채널 가입", "bonus": 0.10},
        ],
        "description": "5천만 원 이상 목돈 예치 고객 대상 (가상 상품).",
    },
    {
        "product_id": "DP06", "product_name": "단기 회전 정기예금(가상)", "join_way": "스마트폰, 인터넷",
        "join_member": "실명의 개인", "min_amount": 1_000_000, "max_amount": 0, "min_age": 0, "max_age": 200,
        "spread": 0.55, "rate_beta": 0.95, "terms": [1, 3, 6],
        "conditions": [
            {"code": "digital_join", "name": "비대면 채널 가입", "bonus": 0.05},
        ],
        "description": "1~6개월 단기 운용 정기예금 (가상 상품).",
    },
    {
        "product_id": "DP07", "product_name": "일반 정기예금(가상)", "join_way": "영업점, 인터넷, 스마트폰",
        "join_member": "실명의 개인", "min_amount": 100_000, "max_amount": 0, "min_age": 0, "max_age": 200,
        "spread": 0.05, "rate_beta": 0.70, "terms": [1, 3, 6, 12, 24, 36],
        "conditions": [],
        "description": "우대조건이 없는 기본형 정기예금 (가상 상품).",
    },
]

DEMO_PERSONAS = [
    {
        "customer_id": "C0001", "name": "김하늘", "age": 34, "gender": "여", "occupation": "회사원", "region": "서울",
        "monthly_income": 4_200_000, "risk_profile": "안정추구형", "marketing_consent": 1, "preferred_channel": "모바일",
        "preferred_term": 12, "salary_transfer": 1, "customer_since": 2015,
        "persona": "[시연] 입출금 계좌 여유자금 보유 · 정기예금 미보유",
        "dda": 31_000_000, "deposits": [], "spend_ratio": 0.72,
    },
    {
        "customer_id": "C0002", "name": "이준호", "age": 52, "gender": "남", "occupation": "자영업", "region": "경기",
        "monthly_income": 6_500_000, "risk_profile": "위험중립형", "marketing_consent": 1, "preferred_channel": "모바일",
        "preferred_term": 12, "salary_transfer": 0, "customer_since": 2004,
        "persona": "[시연] 정기예금 만기 임박 (시뮬레이션 시작 20일 후 만기)",
        "dda": 8_000_000, "deposits": [{"amount": 50_000_000, "term": 12, "days_to_maturity": 20, "rate": 3.40}],
        "spend_ratio": 0.80,
    },
    {
        "customer_id": "C0003", "name": "박서연", "age": 27, "gender": "여", "occupation": "사회초년생", "region": "서울",
        "monthly_income": 3_100_000, "risk_profile": "안정형", "marketing_consent": 1, "preferred_channel": "모바일",
        "preferred_term": 12, "salary_transfer": 1, "customer_since": 2022,
        "persona": "[시연] 금리 민감 고객 · 금리 상승 시 알림 희망",
        "dda": 12_000_000, "deposits": [], "spend_ratio": 0.65,
    },
    {
        "customer_id": "C0004", "name": "최민수", "age": 67, "gender": "남", "occupation": "은퇴", "region": "부산",
        "monthly_income": 2_400_000, "risk_profile": "안정형", "marketing_consent": 0, "preferred_channel": "영업점",
        "preferred_term": 12, "salary_transfer": 1, "customer_since": 1998,
        "persona": "[시연] 마케팅 수신 미동의 · 넛지 발송 제한 사례",
        "dda": 45_000_000, "deposits": [{"amount": 100_000_000, "term": 12, "days_to_maturity": 75, "rate": 3.55}],
        "spend_ratio": 0.85,
    },
    {
        "customer_id": "C0005", "name": "정유진", "age": 41, "gender": "여", "occupation": "전문직", "region": "서울",
        "monthly_income": 9_000_000, "risk_profile": "위험중립형", "marketing_consent": 1, "preferred_channel": "모바일",
        "preferred_term": 6, "salary_transfer": 1, "customer_since": 2010,
        "persona": "[시연] 최근 목돈(성과급) 유입",
        "dda": 52_000_000, "deposits": [], "spend_ratio": 0.60, "bonus_last_month": 27_000_000,
    },
]

MONTHS = ["2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11"]


def _add_months(d: date, months: int) -> date:
    y = d.year + (d.month - 1 + months) // 12
    m = (d.month - 1 + months) % 12 + 1
    day = min(d.day, [31, 29 if y % 4 == 0 and (y % 100 != 0 or y % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1])
    return date(y, m, day)


def _round_unit(x: float, unit: int = 10_000) -> int:
    return int(max(0, round(x / unit) * unit))


def build_products() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, rate_rows = [], []
    for p in PRODUCT_DEFS:
        rows.append({
            "product_id": p["product_id"], "product_name": p["product_name"], "product_type": "정기예금",
            "join_way": p["join_way"], "join_member": p["join_member"], "min_amount": p["min_amount"],
            "max_amount": p["max_amount"], "min_age": p["min_age"], "max_age": p["max_age"],
            "preferential_conditions": json.dumps(p["conditions"], ensure_ascii=False),
            "description": p["description"], "rate_beta": p["rate_beta"],
            "evidence_type": "SYNTHETIC", "source": "연구진 생성 가상 상품 (실제 상품 아님)",
        })
        short_bonus = 0.25 if p["product_id"] == "DP06" else 0.0
        for term in p["terms"]:
            base = config.SIM_START_INDEX + p["spread"] + TERM_PREMIUM[term] + (short_bonus if term <= 6 else 0)
            rate_rows.append({"product_id": p["product_id"], "term_months": term, "base_rate": round(base, 2)})
    return pd.DataFrame(rows), pd.DataFrame(rate_rows)


def _random_name(rng: np.random.Generator) -> str:
    return str(rng.choice(SURNAMES)) + str(rng.choice(GIVEN_SYLLABLES)) + str(rng.choice(GIVEN_SYLLABLES))


def _occupation_for_age(rng: np.random.Generator, age: int) -> str:
    if age < 28:
        return str(rng.choice(["사회초년생", "회사원", "프리랜서"], p=[0.5, 0.4, 0.1]))
    if age >= 63:
        return str(rng.choice(["은퇴", "자영업", "주부"], p=[0.7, 0.2, 0.1]))
    return str(rng.choice(["회사원", "공무원", "전문직", "자영업", "주부", "프리랜서"], p=[0.45, 0.12, 0.12, 0.16, 0.08, 0.07]))


INCOME_MEDIAN = {
    "회사원": 4_300_000, "공무원": 4_000_000, "전문직": 7_500_000, "자영업": 5_000_000, "주부": 1_800_000,
    "은퇴": 2_200_000, "사회초년생": 2_900_000, "프리랜서": 3_300_000,
}


def build_customers(rng: np.random.Generator, n: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    customers, accounts, flows = [], [], []
    start = config.SIM_START_DATE
    acct_seq = 1

    def add_account(cid, acct_type, balance, rate=0.1, term=None, open_d=None, mat_d=None, product_id="", product_name=""):
        nonlocal acct_seq
        accounts.append({
            "account_id": f"A{acct_seq:05d}", "customer_id": cid, "account_type": acct_type,
            "product_id": product_id, "product_name": product_name, "balance": int(balance),
            "interest_rate": round(rate, 2), "term_months": term,
            "open_date": open_d.isoformat() if open_d else "", "maturity_date": mat_d.isoformat() if mat_d else "",
            "status": "정상",
        })
        acct_seq += 1

    def add_flows(cid, income, spend_ratio, dda_balance, bonus_last_month=0):
        inflows = [income * rng.normal(1.0, 0.04) for _ in MONTHS]
        outflows = [income * spend_ratio * rng.normal(1.0, 0.08) for _ in MONTHS]
        if bonus_last_month:
            inflows[-1] += bonus_last_month
        elif rng.random() < 0.08:  # occasional one-off inflow (bonus, sale proceeds, etc.)
            inflows[-1] += income * rng.uniform(1.0, 3.0)
        balances = [0.0] * len(MONTHS)
        balances[-1] = dda_balance
        for i in range(len(MONTHS) - 1, 0, -1):
            balances[i - 1] = max(0.0, balances[i] - (inflows[i] - outflows[i]))
        for m, inf, out, bal in zip(MONTHS, inflows, outflows, balances):
            flows.append({"customer_id": cid, "month": m, "inflow": _round_unit(inf), "outflow": _round_unit(out), "end_balance": _round_unit(bal)})

    # Demo personas first (deterministic)
    for p in DEMO_PERSONAS:
        cid = p["customer_id"]
        customers.append({k: p[k] for k in [
            "customer_id", "name", "age", "gender", "occupation", "region", "monthly_income", "risk_profile",
            "marketing_consent", "preferred_channel", "preferred_term", "salary_transfer", "customer_since", "persona"]})
        add_account(cid, "입출금", p["dda"], 0.1, product_name="입출금 통장(가상)")
        for d in p["deposits"]:
            mat = start + timedelta(days=d["days_to_maturity"])
            opened = _add_months(mat, -d["term"])
            add_account(cid, "정기예금", d["amount"], d["rate"], d["term"], opened, mat, "LEGACY", "기존 정기예금(가상)")
        add_flows(cid, p["monthly_income"], p["spend_ratio"], p["dda"], p.get("bonus_last_month", 0))

    # Random customers
    for i in range(len(DEMO_PERSONAS) + 1, n + 1):
        cid = f"C{i:04d}"
        age = int(np.clip(rng.normal(46, 14), 20, 85))
        occupation = _occupation_for_age(rng, age)
        income = _round_unit(INCOME_MEDIAN[occupation] * rng.lognormal(0, 0.35), 10_000)
        risk = str(rng.choice(RISK_PROFILES, p=[0.30, 0.30, 0.22, 0.12, 0.06] if age >= 55 else [0.15, 0.25, 0.30, 0.20, 0.10]))
        salaried = occupation in ("회사원", "공무원", "전문직", "사회초년생")
        customers.append({
            "customer_id": cid, "name": _random_name(rng), "age": age, "gender": str(rng.choice(["남", "여"])),
            "occupation": occupation, "region": str(rng.choice(REGIONS, p=REGION_WEIGHTS)), "monthly_income": income,
            "risk_profile": risk, "marketing_consent": int(rng.random() < 0.68),
            "preferred_channel": "모바일" if rng.random() < (0.85 if age < 55 else 0.45) else "영업점",
            "preferred_term": int(rng.choice([6, 12, 24], p=[0.25, 0.55, 0.20])),
            "salary_transfer": int(salaried and rng.random() < 0.65) if occupation != "은퇴" else int(rng.random() < 0.5),
            "customer_since": int(rng.integers(1995, 2026)), "persona": "",
        })
        dda = _round_unit(income * rng.lognormal(np.log(2.2), 0.85))
        dda = int(np.clip(dda, 100_000, 300_000_000))
        add_account(cid, "입출금", dda, 0.1, product_name="입출금 통장(가상)")

        if rng.random() < 0.42:
            for _ in range(1 if rng.random() < 0.8 else 2):
                term = int(rng.choice([6, 12, 24, 36], p=[0.2, 0.55, 0.15, 0.10]))
                amount = int(np.clip(_round_unit(rng.lognormal(np.log(28_000_000), 0.8), 1_000_000), 1_000_000, 300_000_000))
                days = int(rng.integers(3, min(360, term * 30)))
                mat = start + timedelta(days=days)
                opened = _add_months(mat, -term)
                add_account(cid, "정기예금", amount, float(rng.uniform(2.6, 3.8)), term, opened, mat, "LEGACY", "기존 정기예금(가상)")
        if rng.random() < 0.30:
            monthly = _round_unit(rng.choice([100_000, 200_000, 300_000, 500_000, 1_000_000]))
            months_paid = int(rng.integers(1, 24))
            opened = start - timedelta(days=30 * months_paid)
            add_account(cid, "적금", monthly * months_paid, float(rng.uniform(3.0, 4.2)), 24, opened, _add_months(opened, 24), "", "정기적금(가상)")
        if rng.random() < 0.25:
            loan = _round_unit(rng.lognormal(np.log(60_000_000), 0.9), 1_000_000)
            add_account(cid, "대출", int(np.clip(loan, 5_000_000, 500_000_000)), float(rng.uniform(3.8, 6.5)), product_name="가계대출(가상)")
        add_flows(cid, income, float(rng.uniform(0.55, 1.0)), dda)

    cust_df = pd.DataFrame(customers)
    acct_df = pd.DataFrame(accounts)
    # Segment by total financial assets (deposits only, excluding loans)
    assets = acct_df[acct_df["account_type"] != "대출"].groupby("customer_id")["balance"].sum()
    cust_df["segment"] = cust_df["customer_id"].map(
        lambda c: "VIP" if assets.get(c, 0) >= 150_000_000 else ("우수" if assets.get(c, 0) >= 50_000_000 else "일반"))
    cust_df["evidence_type"] = "SYNTHETIC"
    cols = ["customer_id", "name", "age", "gender", "occupation", "region", "segment", "monthly_income", "risk_profile",
            "marketing_consent", "preferred_channel", "preferred_term", "salary_transfer", "customer_since", "persona", "evidence_type"]
    acct_df["term_months"] = acct_df["term_months"].astype("Int64")
    return cust_df[cols], acct_df, pd.DataFrame(flows)


def generate_all(seed: int = config.RANDOM_SEED, out_dir: Path = config.SEED_DIR, n_customers: int = config.N_CUSTOMERS) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    products, rates = build_products()
    customers, accounts, flows = build_customers(rng, n_customers)
    tables = {
        "customers": customers, "accounts": accounts, "monthly_cashflows": flows,
        "products": products, "product_rates": rates,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    return tables


if __name__ == "__main__":
    t = generate_all()
    for k, v in t.items():
        print(f"{k}: {len(v)} rows")
