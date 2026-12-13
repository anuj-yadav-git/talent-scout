"""Tests for search_jobs tool (fixtures, cache, retries/errors) and dedupe_filter."""

from __future__ import annotations

import httpx
import pytest

from scout import config
from scout.nodes.dedupe import dedupe_filter_node
from scout.schemas import HiringRequest, Posting, SearchPlan
from scout.tools import _make_cache_key, execute_search_jobs


def test_search_jobs_fixture_replay(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_FIXTURES", "true")
    monkeypatch.setattr("scout.tools.CACHE_DIR", tmp_path / "cache")

    resp = execute_search_jobs(
        what="Data Analyst",
        where="Bangalore",
        country="in",
        max_days_old=30,
        page=1,
        results_per_page=50,
    )
    assert resp["ok"] is True
    assert resp["source"] == "fixture"
    assert len(resp["results"]) == 36
    first = resp["results"][0]
    assert set(first.keys()) == {
        "id",
        "title",
        "company",
        "location",
        "created",
        "salary_min",
        "salary_max",
        "salary_is_predicted",
        "description",
        "url",
    }
    assert isinstance(first["salary_is_predicted"], bool)


def test_fixture_mode_bypasses_stale_disk_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_PROVIDER", "remotive")
    monkeypatch.setenv("USE_FIXTURES", "true")
    monkeypatch.setattr("scout.tools.CACHE_DIR", tmp_path / "cache")

    cache_key = _make_cache_key(
        "remotive",
        "Data Analyst",
        "Bangalore",
        "in",
        30,
        1,
        50,
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / f"{cache_key}.json").write_text(
        '{"ok": true, "count": 1, "results": [{"id": "stale"}]}',
        encoding="utf-8",
    )

    resp = execute_search_jobs(
        "Data Analyst",
        "Bangalore",
        country="in",
        max_days_old=30,
    )

    assert resp["source"] == "fixture"
    assert resp["count"] == 36


def test_search_jobs_disk_cache_hit(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_PROVIDER", "adzuna")
    monkeypatch.setenv("USE_FIXTURES", "false")
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.setattr("scout.tools.CACHE_DIR", tmp_path / "cache")

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "123",
                        "title": "Data Analyst",
                        "company": {"display_name": "Acme"},
                        "location": {"display_name": "London"},
                        "created": "2026-12-01T00:00:00Z",
                        "salary_min": 50000,
                        "salary_max": 60000,
                        "salary_is_predicted": "0",
                        "description": "SQL and Python",
                        "redirect_url": "https://example.com/123",
                    }
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    first = execute_search_jobs("Data Analyst", "London", country="gb", client=client)
    second = execute_search_jobs("Data Analyst", "London", country="gb", client=client)

    assert calls == 1
    assert first["source"] == "adzuna"
    assert second["source"] == "cache"
    assert second["results"][0]["id"] == "123"


def test_search_jobs_returns_structured_error_on_429(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_FIXTURES", "false")
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.setattr("scout.tools.CACHE_DIR", tmp_path / "cache")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Rate limit exceeded")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    resp = execute_search_jobs("Data Analyst", "London", country="gb", client=client)

    assert resp["ok"] is False
    assert resp["status_code"] == 429
    assert resp["results"] == []


def test_search_jobs_unsupported_country(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_PROVIDER", "adzuna")
    monkeypatch.setattr("scout.tools.CACHE_DIR", tmp_path / "cache")
    resp = execute_search_jobs("Data Analyst", "Tokyo", country="jp")
    assert resp["ok"] is False
    assert "Unsupported Adzuna country" in resp["error"]


def test_validate_startup_config_fails_fast_without_keys(monkeypatch):
    monkeypatch.setenv("JOBS_PROVIDER", "adzuna")
    monkeypatch.setenv("USE_FIXTURES", "false")
    monkeypatch.setenv("LLM_PROVIDER", "google")
    monkeypatch.setenv("ADZUNA_APP_ID", "")
    monkeypatch.setenv("ADZUNA_APP_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")

    with pytest.raises(RuntimeError, match="ADZUNA_APP_ID"):
        config.validate_startup_config()


def test_dedupe_filter_removes_id_signature_dupes_and_irrelevant():
    postings = [
        Posting(id="1", title="Data Analyst", company="Flipkart", location="Bangalore"),
        Posting(id="1", title="Data Analyst", company="Flipkart", location="Bangalore"),
        Posting(id="2", title="Data Analyst!", company="Flipkart", location="Bangalore"),
        Posting(id="3", title="Senior Data Analyst", company="Swiggy", location="Bangalore"),
        Posting(id="4", title="HR Operations Executive", company="Acme", location="Bangalore"),
    ]
    out = dedupe_filter_node(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
            "plan": SearchPlan(
                title_variants=["Data Analyst", "Senior Data Analyst"],
                location="Bangalore",
                country_code="in",
            ),
            "postings": postings,
        }
    )
    kept_ids = [p.id for p in out["postings"]]
    assert kept_ids == ["1", "3"]
    assert out["dropped_duplicates"] == 2
    assert out["dropped_irrelevant"] == 1


def test_search_jobs_remotive_provider_keyless(monkeypatch, tmp_path):
    monkeypatch.setenv("USE_FIXTURES", "false")
    monkeypatch.setenv("JOBS_PROVIDER", "remotive")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    monkeypatch.setattr("scout.tools.CACHE_DIR", tmp_path / "cache")

    config.validate_startup_config()

    def handler(request: httpx.Request) -> httpx.Response:
        assert "remotive.com/api/remote-jobs" in str(request.url)
        return httpx.Response(
            200,
            json={
                "job-count": 1,
                "jobs": [
                    {
                        "id": 991,
                        "title": "Senior Data Analyst",
                        "company_name": "RemoteCo",
                        "candidate_required_location": "Worldwide",
                        "publication_date": "2026-12-10T10:00:00",
                        "description": "<p>Need <b>SQL</b> and Python.</p>",
                        "url": "https://remotive.com/remote-jobs/991",
                    }
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    resp = execute_search_jobs("Data Analyst", "Remote", country="us", client=client)

    assert resp["ok"] is True
    assert resp["source"] == "remotive"
    assert resp["results"][0]["id"] == "remotive-991"
    assert resp["results"][0]["company"] == "RemoteCo"
    assert resp["results"][0]["description"] == "Need SQL and Python."
