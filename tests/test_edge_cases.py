"""Edge-case tests covering PRD Section 9 (>200 postings, 429s, malformed LLM, unsupported country)."""

from __future__ import annotations

import uuid
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from scout.llm import invoke_structured
from scout.nodes.analyse import analyse_fanout_node, fanout_batches
from scout.nodes.fetch import fetch_postings_node
from scout.nodes.intake import intake_node
from scout.schemas import HiringRequest, Posting, SearchPlan


def test_over_200_postings_batched_and_capped(monkeypatch):
    monkeypatch.setenv("MAX_POSTINGS", "150")
    monkeypatch.setenv("MIN_POSTINGS", "30")

    postings = [Posting(id=f"p-{i}", title="Data Analyst", company="Acme") for i in range(220)]
    prep = analyse_fanout_node({"postings": postings})
    assert len(prep["postings"]) == 150
    assert any("Sampled postings" in n for n in prep["run_notes"])

    sends = fanout_batches({"postings": prep["postings"], "request": HiringRequest(role="Data Analyst", location="London")})
    # 150 / 25 = 6 parallel batches
    assert len(sends) == 6
    assert all(len(s.arg["postings"]) == 25 for s in sends)


def test_fetch_postings_continues_on_429_error(monkeypatch):
    def fake_search_invoke(args: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": False,
            "error": "Adzuna HTTP 429",
            "status_code": 429,
            "results": [],
        }

    monkeypatch.setattr("scout.nodes.fetch.search_jobs", type("T", (), {"invoke": staticmethod(fake_search_invoke)})())
    monkeypatch.setenv("LLM_PROVIDER", "fake")

    plan = SearchPlan(
        title_variants=["Data Analyst", "BI Analyst"],
        location="London",
        country_code="gb",
    )
    out = fetch_postings_node({"plan": plan, "postings": []})
    assert out["postings"] == []
    assert any("429" in n for n in out["run_notes"])


def test_unsupported_country_detected_in_intake(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    out = intake_node({"raw_request": "Data Analyst, Tokyo Japan", "clarify_rounds": 0})
    assert out["needs_clarification"] is True
    assert any("supported" in q.lower() for q in out["questions"])


class _DummySchema(BaseModel):
    name: str
    count: int


class _FakeStructuredRunnable:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = responses
        self._idx = 0

    def invoke(self, messages: Any) -> Any:
        val = self._responses[self._idx]
        self._idx += 1
        if isinstance(val, Exception):
            raise val
        return val


class _FakeModel:
    def __init__(self, responses: list[Any]) -> None:
        self._runnable = _FakeStructuredRunnable(responses)

    def with_structured_output(self, schema: Any) -> _FakeStructuredRunnable:
        return self._runnable


def test_invoke_structured_retries_then_falls_back():
    primary = _FakeModel([ValueError("bad json 1"), ValueError("bad json 2")])
    fallback = _FakeModel([_DummySchema(name="ok", count=42)])

    result = invoke_structured(
        _DummySchema,
        [HumanMessage(content="test")],
        llm=primary,  # type: ignore[arg-type]
        fallback_llm=fallback,  # type: ignore[arg-type]
    )
    assert result.name == "ok"
    assert result.count == 42


class _PlainJSONFallbackModel:
    def with_structured_output(self, schema: Any) -> Any:
        return type(
            "AlwaysFail",
            (),
            {"invoke": lambda self, messages: (_ for _ in ()).throw(ValueError("tool call failed"))},
        )()

    def invoke(self, messages: Any) -> AIMessage:
        return AIMessage(content='{"name":"plain-json","count":7}')


def test_invoke_structured_uses_plain_json_after_structured_fallback_failure():
    primary = _FakeModel([ValueError("bad json 1"), ValueError("bad json 2")])
    fallback = _PlainJSONFallbackModel()

    result = invoke_structured(
        _DummySchema,
        [HumanMessage(content="test")],
        llm=primary,  # type: ignore[arg-type]
        fallback_llm=fallback,  # type: ignore[arg-type]
    )
    assert result.name == "plain-json"
    assert result.count == 7
