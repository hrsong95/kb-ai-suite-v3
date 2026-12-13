"""Multi-year financial model (Phase 4 structure).

Key principles from the research plan:
  * Separate money moved from existing deposits (cannibalisation) from genuinely new deposits.
  * Deposit growth is NOT revenue; revenue = new deposits x net interest spread.
  * Every input must come from the assumption registry with an evidence type; the model refuses
    to run while required assumptions are missing.
"""
from __future__ import annotations

import pandas as pd


def npv(rate: float, cashflows: list[float]) -> float:
    """cashflows[0] is year 0 (usually the initial investment, negative)."""
    return sum(cf / (1 + rate) ** t for t, cf in enumerate(cashflows))


def irr(cashflows: list[float], lo: float = -0.99, hi: float = 10.0, tol: float = 1e-7, max_iter: int = 500) -> float | None:
    """Internal rate of return by bisection; None if no sign change."""
    f_lo, f_hi = npv(lo, cashflows), npv(hi, cashflows)
    if f_lo * f_hi > 0:
        return None
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        f_mid = npv(mid, cashflows)
        if abs(f_mid) < tol:
            return mid
        if f_lo * f_mid < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


def payback_period(cashflows: list[float]) -> float | None:
    """Years until cumulative cash flow turns non-negative (linear interpolation)."""
    cum = 0.0
    for t, cf in enumerate(cashflows):
        prev = cum
        cum += cf
        if cum >= 0 and t > 0:
            return t - 1 + (-prev / cf if cf else 0)
    return None


def build_cashflows(a: dict[str, float | None]) -> pd.DataFrame:
    """Yearly cash-flow table from the assumption registry (values in KRW, rates in %)."""
    required = ["target_customers", "treated_response_rate", "control_response_rate", "avg_new_deposit", "cannibalization_rate",
                "avg_holding_years", "net_interest_spread", "initial_build_cost", "annual_run_cost", "discount_rate", "analysis_years"]
    missing = [k for k in required if a.get(k) is None]
    if missing:
        raise ValueError(f"필수 가정 미입력: {missing}")
    years = int(a["analysis_years"])
    growth = (a.get("annual_growth") or 0.0) / 100
    uplift = (a["treated_response_rate"] - a["control_response_rate"]) / 100   # incremental response rate
    rows = [{"year": 0, "target_customers": 0, "incremental_customers": 0, "gross_new_deposits": 0, "net_new_deposits": 0,
             "deposit_balance": 0, "revenue": 0, "run_cost": 0, "investment": a["initial_build_cost"],
             "cash_flow": -a["initial_build_cost"]}]
    cohorts: list[float] = []
    for y in range(1, years + 1):
        customers = a["target_customers"] * (1 + growth) ** (y - 1)
        incremental = customers * uplift
        gross = incremental * a["avg_new_deposit"]
        net = gross * (1 - a["cannibalization_rate"] / 100)
        cohorts.append(net)
        hold = a["avg_holding_years"]
        # balance still held from earlier cohorts (simple linear run-off over the holding period)
        balance = sum(c * max(0.0, 1 - (y - i - 1) / hold) for i, c in enumerate(cohorts) if (y - i - 1) < hold)
        revenue = balance * a["net_interest_spread"] / 100
        cash = revenue - a["annual_run_cost"]
        rows.append({"year": y, "target_customers": customers, "incremental_customers": incremental, "gross_new_deposits": gross,
                     "net_new_deposits": net, "deposit_balance": balance, "revenue": revenue, "run_cost": a["annual_run_cost"],
                     "investment": 0, "cash_flow": cash})
    return pd.DataFrame(rows)


def evaluate(a: dict[str, float | None]) -> dict:
    cf = build_cashflows(a)
    flows = cf["cash_flow"].tolist()
    total_cost = a["initial_build_cost"] + a["annual_run_cost"] * int(a["analysis_years"])
    gain = cf["revenue"].sum()
    return {"table": cf, "npv": npv(a["discount_rate"] / 100, flows), "irr": irr(flows),
            "roi": (gain - total_cost) / total_cost if total_cost else None, "payback_years": payback_period(flows)}


def sensitivity(a: dict[str, float | None], keys: list[str], pct: float = 0.2) -> pd.DataFrame:
    """NPV change when each assumption moves +/- pct (one at a time)."""
    base = evaluate(a)["npv"]
    rows = []
    for k in keys:
        if a.get(k) in (None, 0):
            continue
        lo, hi = dict(a), dict(a)
        lo[k], hi[k] = a[k] * (1 - pct), a[k] * (1 + pct)
        rows.append({"assumption": k, "npv_low": evaluate(lo)["npv"], "npv_high": evaluate(hi)["npv"], "npv_base": base})
    return pd.DataFrame(rows)
