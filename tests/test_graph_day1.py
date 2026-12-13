"""End-to-end Milestone 1 graph tests (intake, interrupt/resume, fetch, dedupe)."""

from __future__ import annotations

import uuid

from langgraph.types import Command

from scout.graph import build_graph


def test_clear_request_skips_clarify_and_fetches(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_FIXTURES", "true")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("MIN_POSTINGS", "30")
    monkeypatch.setattr("scout.tools.CACHE_DIR", tmp_path / "cache")

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config=config)

    assert "__interrupt__" not in result
    assert result["request"].role == "Data Analyst"
    assert result["request"].country_code == "in"
    assert result.get("clarify_rounds", 0) == 0
    assert len(result["postings"]) >= 30
    assert result["dropped_duplicates"] >= 1
    assert result["dropped_irrelevant"] >= 1


def test_ambiguous_request_pauses_and_resumes_same_thread(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_FIXTURES", "true")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("MIN_POSTINGS", "30")
    monkeypatch.setattr("scout.tools.CACHE_DIR", tmp_path / "cache")

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    paused = graph.invoke({"raw_request": "Engineer, Texas"}, config=config)
    assert "__interrupt__" in paused
    questions = paused["__interrupt__"][0].value["questions"]
    assert 1 <= len(questions) <= 3

    resumed = graph.invoke(
        Command(resume=["Software", "Austin", "Senior"]),
        config=config,
    )
    assert "__interrupt__" not in resumed
    assert resumed["clarify_rounds"] == 1
    assert resumed["answers"] == ["Software", "Austin", "Senior"]
    assert resumed["request"].role == "Software Engineer"
    assert resumed["request"].location == "Austin"
    assert resumed["request"].country_code == "us"
    assert len(resumed["postings"]) >= 30


def test_vague_answer_asks_once_more_then_proceeds(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_FIXTURES", "true")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("MIN_POSTINGS", "30")
    monkeypatch.setattr("scout.tools.CACHE_DIR", tmp_path / "cache")

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    paused1 = graph.invoke({"raw_request": "Engineer, Texas"}, config=config)
    assert "__interrupt__" in paused1

    paused2 = graph.invoke(Command(resume=["idk"]), config=config)
    assert "__interrupt__" in paused2

    finished = graph.invoke(Command(resume=["whatever"]), config=config)
    assert "__interrupt__" not in finished
    assert finished["clarify_rounds"] == 2
    assert any("Assumption:" in note for note in finished["run_notes"])
    assert len(finished["postings"]) >= 30
