"""Broaden search node for low-posting retries (max 2 attempts)."""

from __future__ import annotations

from typing import Any

from scout.state import AgentState


def broaden_search_node(state: AgentState) -> dict[str, Any]:
    """Widen search parameters up to 2 attempts when too few postings are found."""
    attempts = state.get("fetch_attempts", 0) + 1
    plan = state["plan"].model_copy(deep=True)
    request = state["request"]

    if attempts == 1:
        plan.max_days_old = 90
        action = "widened max_days_old from 30 to 90"
    else:
        base_role = request.role.strip()
        tokens = base_role.split()
        broader_role = tokens[-1] if len(tokens) > 1 else f"{base_role} Specialist"
        added: list[str] = []
        for candidate in (broader_role, f"Junior {base_role}", f"Lead {base_role}"):
            if candidate not in plan.title_variants and len(plan.title_variants) < 6:
                plan.title_variants.append(candidate)
                added.append(candidate)
        if "," in plan.location:
            # Widen from city, state -> state/region
            plan.location = plan.location.split(",")[-1].strip()
            action = f"widened location to '{plan.location}' and added variants {added}"
        else:
            action = f"added broader title variants {added}"

    return {
        "plan": plan,
        "fetch_attempts": attempts,
        "run_notes": [f"Broaden search attempt {attempts}: {action}."],
    }
