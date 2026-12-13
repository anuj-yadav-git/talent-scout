"""End-to-end Milestone 2 graph tests (Send fan-out, stats grounding, broaden, edge cases)."""

from __future__ import annotations

import uuid

from langgraph.types import Command

from scout.graph import build_graph


def test_full_day2_brief_on_bangalore_fixtures(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_FIXTURES", "true")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("MIN_POSTINGS", "30")
    monkeypatch.setattr("scout.tools.CACHE_DIR", tmp_path / "cache")

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config=config)

    stats = result["stats"]
    brief = result["brief"]
    md = result["brief_markdown"]

    assert stats.total_postings == len(result["postings"])
    assert brief.run_notes.postings_analysed == stats.total_postings
    assert brief.hiring_outlook in {"Favourable", "Competitive", "Hard to fill"}
    assert "supply" in brief.outlook_reason.lower()
    assert len(brief.insights) >= 2
    assert "# Talent Market Brief:" in md
    assert str(stats.total_postings) in md


def test_full_day2_brief_after_hitl_resume(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_FIXTURES", "true")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("MIN_POSTINGS", "30")
    monkeypatch.setattr("scout.tools.CACHE_DIR", tmp_path / "cache")

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    paused = graph.invoke({"raw_request": "Engineer, Texas"}, config=config)
    assert "__interrupt__" in paused

    finished = graph.invoke(Command(resume=["Software", "Austin", "Senior"]), config=config)
    assert finished["brief"].run_notes.questions_asked
    assert finished["brief"].run_notes.answers == ["Software", "Austin", "Senior"]
    assert finished["stats"].total_postings >= 30
    assert "Software Engineer" in finished["brief_markdown"]


def test_empty_results_triggers_max_two_broaden_and_insufficient_pay(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_FIXTURES", "true")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("MIN_POSTINGS", "30")
    monkeypatch.setattr("scout.tools.CACHE_DIR", tmp_path / "cache")

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    # No fixture matches "Quantum Cartographer, London" -> 0 postings -> 2 broaden retries -> Low confidence
    result = graph.invoke({"raw_request": "Quantum Cartographer, London"}, config=config)

    assert result["fetch_attempts"] == 2
    assert result["stats"].total_postings == 0
    assert result["stats"].is_limited_data is True
    assert result["brief"].recommendations.salary_band == "insufficient data"
    assert all(i.confidence == "Low" for i in result["brief"].insights)
