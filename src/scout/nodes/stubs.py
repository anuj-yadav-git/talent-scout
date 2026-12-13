"""Milestone 1 placeholder stubs for Day 2 nodes (broaden_search & analysis pipeline)."""

from __future__ import annotations

from typing import Any

from scout.state import AgentState


def broaden_search_node(state: AgentState) -> dict[str, Any]:
    """Widen search parameters up to 2 attempts when too few postings are returned."""
    attempts = state.get("fetch_attempts", 0) + 1
    plan = state["plan"].model_copy(deep=True)

    if attempts == 1:
        plan.max_days_old = 90
        action = "widened max_days_old to 90"
    else:
        base_role = state["request"].role
        extra = f"{base_role} Specialist"
        if extra not in plan.title_variants:
            plan.title_variants.append(extra)
        action = f"added broader title variant '{extra}'"

    return {
        "plan": plan,
        "fetch_attempts": attempts,
        "run_notes": [f"Broaden search attempt {attempts}: {action}."],
    }


def downstream_stub_node(state: AgentState) -> dict[str, Any]:
    """Day 1 placeholder for Day 2 analysis, brief writing, and rendering."""
    postings_count = len(state.get("postings", []))
    return {
        "run_notes": [
            f"Milestone 1 skeleton finished with {postings_count} filtered posting(s); Day 2 analysis pending."
        ]
    }
