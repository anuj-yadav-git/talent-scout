"""Typed LangGraph state definition for Talent Market Scout."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from scout.schemas import (
    BatchAnalysis,
    HiringRequest,
    MarketBrief,
    MarketStats,
    Posting,
    SearchPlan,
)


class AgentState(TypedDict, total=False):
    """Shared state passed across LangGraph nodes.

    Reducers (`operator.add`) are used only where parallel branches or multiple
    nodes append incrementally (`batch_results` and `run_notes`).
    """

    # Input & parsed request
    raw_request: str
    request: HiringRequest

    # Clarification (HITL)
    needs_clarification: bool
    questions: list[str]
    answers: list[str]
    clarify_rounds: int

    # Planning
    plan: SearchPlan
    plan_approved: bool

    # Gathering & deduplication
    postings: list[Posting]
    fetch_attempts: int
    raw_posting_count: int
    dropped_duplicates: int
    dropped_irrelevant: int

    # Analysis (fan-out/fan-in)
    batch_results: Annotated[list[BatchAnalysis], operator.add]
    stats: MarketStats

    # Output & observability
    brief: MarketBrief
    brief_markdown: str
    run_notes: Annotated[list[str], operator.add]
