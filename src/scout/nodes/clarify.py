"""Human-in-the-loop clarification node using LangGraph interrupt()."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from scout.state import AgentState


def clarify_node(state: AgentState) -> dict[str, Any]:
    """Pause execution to collect clarifying answers from the user.

    Keep this node free of side effects before `interrupt()` because LangGraph
    re-executes the node from the top when resumed via `Command(resume=...)`.
    """
    questions = state.get("questions", [])
    raw_answers = interrupt({"questions": questions})

    if isinstance(raw_answers, list):
        answers = [str(item).strip() for item in raw_answers]
    elif isinstance(raw_answers, str):
        answers = [raw_answers.strip()]
    else:
        answers = [str(raw_answers)]

    rounds = state.get("clarify_rounds", 0) + 1
    note = f"Clarification round {rounds}: asked {len(questions)} question(s), received {answers}."

    return {
        "answers": answers,
        "clarify_rounds": rounds,
        "run_notes": [note],
    }
