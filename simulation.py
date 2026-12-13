"""Virtual rate simulation (NOT real-time monitoring).

A virtual market-rate index moves week by week according to a chosen scenario. Product base rates
follow the index with a product-specific pass-through (rate_beta). The simulation clock is stored in
SQLite so the staff and customer screens see the same virtual date.
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from core import config, database

SCENARIOS = {
    "flat": ("횡보", "가상 지표가 소폭 등락하며 큰 변화 없음"),
    "rising": ("금리 상승", "5·13·26·39주차에 각 +0.25%p 인상 (가상)"),
    "falling": ("금리 하락", "5·13·26·39주차에 각 -0.25%p 인하 (가상)"),
    "volatile": ("변동성 확대", "주간 변동폭이 큰 무작위 경로 (가상)"),
}
STEP_WEEKS = [5, 13, 26, 39]
_SEED_OFFSET = {"flat": 11, "rising": 23, "falling": 37, "volatile": 41}  # stable across processes


def scenario_path(scenario: str, seed: int = config.RANDOM_SEED, weeks: int = config.SIM_MAX_WEEKS) -> np.ndarray:
    rng = np.random.default_rng(seed + _SEED_OFFSET.get(scenario, 0))
    path = np.full(weeks + 1, config.SIM_START_INDEX, dtype=float)
    noise = rng.normal(0, 0.008, weeks + 1).cumsum()
    noise -= noise[0]
    if scenario == "rising":
        jumps = np.array([0.25 * sum(1 for w in STEP_WEEKS if s >= w) for s in range(weeks + 1)])
        path = path + jumps + noise * 0.5
    elif scenario == "falling":
        jumps = np.array([-0.25 * sum(1 for w in STEP_WEEKS if s >= w) for s in range(weeks + 1)])
        path = path + jumps + noise * 0.5
    elif scenario == "volatile":
        walk = rng.normal(0, 0.06, weeks + 1).cumsum()
        walk -= walk[0]
        path = path + walk
    else:
        path = path + noise
    path[0] = config.SIM_START_INDEX
    return np.round(np.clip(path, 0.25, 8.0), 3)


# ------------------------------------------------------------------ state
def get_sim_state() -> dict:
    return {
        "scenario": database.get_state("scenario", "rising"),
        "step": int(database.get_state("step", 0)),
        "shocks": database.get_state("shocks", []),
    }


def set_scenario(scenario: str) -> None:
    """Changing the scenario restarts the virtual clock (the path would otherwise jump)."""
    database.set_state("scenario", scenario)
    database.set_state("step", 0)
    database.set_state("shocks", [])
    database.log_event("연구자", "시나리오 변경", scenario, SCENARIOS[scenario][0])


def set_step(step: int) -> None:
    database.set_state("step", int(max(0, min(step, config.SIM_MAX_WEEKS))))


def add_shock(delta: float) -> None:
    st = get_sim_state()
    shocks = st["shocks"] + [{"step": st["step"], "delta": float(delta)}]
    database.set_state("shocks", shocks)
    database.log_event("연구자", "금리 충격 적용", f"{st['step']}주차", f"{delta:+.2f}%p")


def sim_date(step: int | None = None) -> date:
    if step is None:
        step = get_sim_state()["step"]
    return config.SIM_START_DATE + timedelta(days=7 * int(step))


def index_series(include_future: bool = False) -> pd.DataFrame:
    st = get_sim_state()
    path = scenario_path(st["scenario"]).copy()
    for s in st["shocks"]:
        path[int(s["step"]):] += float(s["delta"])
    last = config.SIM_MAX_WEEKS if include_future else st["step"]
    steps = list(range(0, last + 1))
    return pd.DataFrame({
        "step": steps,
        "sim_date": [sim_date(s) for s in steps],
        "index_rate": [round(float(path[s]), 3) for s in steps],
    })


def index_at(step: int | None = None) -> float:
    st = get_sim_state()
    step = st["step"] if step is None else step
    df = index_series(include_future=True)
    return float(df.loc[df["step"] == step, "index_rate"].iloc[0])


# ------------------------------------------------------------------ product rates
def _rate_table() -> pd.DataFrame:
    return database.query_df(
        "SELECT r.product_id, r.term_months, r.base_rate AS initial_rate, p.product_name, p.rate_beta, "
        "p.preferential_conditions FROM product_rates r JOIN products p USING(product_id)"
    )


def rates_at(step: int | None = None, _index: pd.DataFrame | None = None, _table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Base and maximum (all conditions met) rates for every product/term at a simulation step."""
    if step is None:
        step = get_sim_state()["step"]
    idx = _index if _index is not None else index_series(include_future=True)
    delta = float(idx.loc[idx["step"] == step, "index_rate"].iloc[0]) - config.SIM_START_INDEX
    df = (_table if _table is not None else _rate_table()).copy()
    df["base_rate"] = (df["initial_rate"] + df["rate_beta"] * delta).clip(lower=0.10).round(2)
    df["max_bonus"] = df["preferential_conditions"].map(lambda s: round(sum(c["bonus"] for c in json.loads(s or "[]")), 2))
    df["max_rate"] = (df["base_rate"] + df["max_bonus"]).round(2)
    df["step"] = step
    return df.drop(columns=["preferential_conditions"])


def product_rate(product_id: str, term_months: int, step: int | None = None) -> float | None:
    df = rates_at(step)
    row = df[(df["product_id"] == product_id) & (df["term_months"] == term_months)]
    return None if row.empty else float(row["base_rate"].iloc[0])


def rate_history(term_months: int = 12) -> pd.DataFrame:
    """Realised base-rate history up to the current step for one term (for charts)."""
    st = get_sim_state()
    idx = index_series(include_future=True)
    table = _rate_table()
    frames = []
    for s in range(0, st["step"] + 1):
        r = rates_at(s, _index=idx, _table=table)
        r = r[r["term_months"] == term_months][["product_name", "base_rate"]].copy()
        r["step"] = s
        r["sim_date"] = sim_date(s)
        frames.append(r)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
