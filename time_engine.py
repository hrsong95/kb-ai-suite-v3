"""Moves the virtual clock forward and runs the proactive checks at every simulated week."""
from __future__ import annotations

from core import config, database
from services import alerts, nudges, simulation


def advance(weeks: int = 1) -> list[dict]:
    """Advance the simulation; returns the events produced (alerts triggered, auto nudge drafts)."""
    events: list[dict] = []
    state = simulation.get_sim_state()
    start = state["step"]
    end = min(start + int(weeks), config.SIM_MAX_WEEKS)
    for step in range(start + 1, end + 1):
        simulation.set_step(step)
        events += alerts.evaluate_rules(step)
        events += nudges.scan_opportunities(step)
    if end > start:
        database.log_event("연구자", "시뮬레이션 진행", f"{start}→{end}주차", {"events": len(events)})
    return events


def apply_shock(delta: float) -> list[dict]:
    """Apply an immediate virtual rate shock at the current week and re-check alerts."""
    simulation.add_shock(delta)
    step = simulation.get_sim_state()["step"]
    return alerts.evaluate_rules(step)


def reset_clock(scenario: str | None = None) -> None:
    simulation.set_scenario(scenario or simulation.get_sim_state()["scenario"])
