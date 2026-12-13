"""Unit tests for LangGraph conditional routers."""

from __future__ import annotations

from scout.graph import route_clarity, route_enough
from scout.schemas import Posting


def _dummy_postings(n: int) -> list[Posting]:
    return [Posting(id=str(i), title="Data Analyst") for i in range(n)]


def test_route_clarity_clear_goes_to_plan():
    assert route_clarity({"needs_clarification": False, "clarify_rounds": 0}) == "plan_search"


def test_route_clarity_unclear_under_cap_goes_to_clarify():
    assert route_clarity({"needs_clarification": True, "clarify_rounds": 0}) == "clarify"
    assert route_clarity({"needs_clarification": True, "clarify_rounds": 1}) == "clarify"


def test_route_clarity_unclear_at_max_rounds_proceeds_to_plan():
    assert route_clarity({"needs_clarification": True, "clarify_rounds": 2}) == "plan_search"


def test_route_enough_when_sufficient_postings(monkeypatch):
    monkeypatch.setenv("MIN_POSTINGS", "30")
    assert route_enough({"postings": _dummy_postings(30), "fetch_attempts": 0}) == "analyse_fanout"


def test_route_enough_too_few_broadens_up_to_two_attempts(monkeypatch):
    monkeypatch.setenv("MIN_POSTINGS", "30")
    assert route_enough({"postings": _dummy_postings(10), "fetch_attempts": 0}) == "broaden_search"
    assert route_enough({"postings": _dummy_postings(10), "fetch_attempts": 1}) == "broaden_search"


def test_route_enough_proceeds_after_two_broaden_attempts(monkeypatch):
    monkeypatch.setenv("MIN_POSTINGS", "30")
    assert route_enough({"postings": _dummy_postings(5), "fetch_attempts": 2}) == "analyse_fanout"
