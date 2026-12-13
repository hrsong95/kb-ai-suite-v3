"""Registry of financial-model assumptions (Phase 4).

Values start EMPTY on purpose. Each assumption must be filled with a value and an evidence type
(disclosure, literature, own experiment, model output, ...) before the financial model can run.
The earlier study's figures (behaviour change 3%, KRW 15.4bn per year) are NOT used as targets.
"""
from __future__ import annotations

import pandas as pd

from core import database

# assumption_id, category, name, unit, suggested evidence type, note, required
DEFAULT_ASSUMPTIONS: list[tuple[str, str, str, str, str, str, int]] = [
    ("target_customers", "대상", "연간 넛지 대상 고객 수", "명", "MODEL", "타깃 선정 모델 결과 또는 운영 계획", 1),
    ("treated_response_rate", "반응", "처리군(넛지 발송) 정기예금 가입률", "%", "EXPERIMENT", "무작위 실험 또는 선행연구", 1),
    ("control_response_rate", "반응", "통제군 정기예금 가입률", "%", "EXPERIMENT", "무작위 실험 또는 선행연구", 1),
    ("avg_new_deposit", "수신", "가입 고객 1인당 평균 예치액", "원", "MODEL", "가상/공개 데이터 분석", 1),
    ("cannibalization_rate", "수신", "기존 자사 예금에서 이동한 비율 (카니발리제이션)", "%", "ASSUMPTION", "순수 신규 수신과 구분하기 위한 핵심 가정", 1),
    ("avg_holding_years", "수신", "신규 수신 평균 유지기간", "년", "DISCLOSURE", "평균 만기·재예치율 자료", 1),
    ("net_interest_spread", "수익", "신규 수신 운용 순이자 스프레드", "%p", "DISCLOSURE", "예대금리차·NIM 공시 등. 수신액 전체를 수익으로 보지 않음", 1),
    ("initial_build_cost", "비용", "AI 시스템 초기 구축비", "원", "BENCHMARK", "구축 견적·벤치마크", 1),
    ("annual_run_cost", "비용", "연간 운영비 (LLM API·인프라·인력)", "원", "ASSUMPTION", "API 단가 × 사용량 등으로 산정", 1),
    ("discount_rate", "재무", "할인율", "%", "ASSUMPTION", "자본비용 등", 1),
    ("analysis_years", "재무", "분석기간", "년", "ASSUMPTION", "", 1),
    ("annual_growth", "재무", "대상 고객 연간 증가율", "%", "ASSUMPTION", "선택 입력 (미입력 시 0으로 계산)", 0),
]


def ensure_assumption_registry() -> None:
    existing = {r["assumption_id"] for r in database.query_all("SELECT assumption_id FROM assumptions")}
    rows = []
    for aid, cat, name, unit, ev, note, req in DEFAULT_ASSUMPTIONS:
        if aid not in existing:
            rows.append((aid, cat, name, None, unit, ev, "", note, "미확정", req, database.now_str()))
    if rows:
        database.executemany(
            "INSERT INTO assumptions (assumption_id, category, name, value, unit, evidence_type, source, note, status, required, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )


def load_assumptions() -> pd.DataFrame:
    return database.query_df("SELECT * FROM assumptions ORDER BY rowid")


def save_assumptions(df: pd.DataFrame) -> None:
    rows = []
    for r in df.to_dict("records"):
        value = r.get("value")
        value = None if value is None or (isinstance(value, float) and pd.isna(value)) else float(value)
        status = "입력됨" if value is not None else "미확정"
        rows.append((value, r.get("evidence_type") or "ASSUMPTION", r.get("source") or "", r.get("note") or "",
                     status, database.now_str(), r["assumption_id"]))
    database.executemany(
        "UPDATE assumptions SET value=?, evidence_type=?, source=?, note=?, status=?, updated_at=? WHERE assumption_id=?",
        rows,
    )


def missing_required(df: pd.DataFrame) -> list[str]:
    req = df[(df["required"] == 1) & (df["value"].isna())]
    return req["name"].tolist()


def as_dict(df: pd.DataFrame) -> dict[str, float | None]:
    out = {}
    for r in df.to_dict("records"):
        v = r["value"]
        out[r["assumption_id"]] = None if v is None or pd.isna(v) else float(v)
    return out
