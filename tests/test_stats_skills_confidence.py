"""Unit tests for deterministic stats, salary normalization, skill merging, and confidence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from scout.confidence import assign_finding_confidence, compute_hiring_outlook
from scout.schemas import BatchAnalysis, Posting, PostingSkills
from scout.skills import canonicalize_skills, extract_skills_deterministic
from scout.stats import compute_market_stats, normalize_salary_to_annual


def test_skill_alias_merging_and_per_posting_dedupe():
    merged = canonicalize_skills(["postgres", "PostgreSQL", "psql", "powerbi", "Power BI", "sql"])
    assert merged == ["PostgreSQL", "Power BI", "SQL"]


def test_extract_skills_deterministic_finds_canonical_skills():
    skills = extract_skills_deterministic(
        "Looking for PostgreSQL, PowerBI, Big Query, and Python with A/B testing."
    )
    assert set(skills) >= {"PostgreSQL", "Power BI", "BigQuery", "Python", "A/B Testing"}


def test_salary_normalization_ignores_predicted_and_converts_hourly_monthly():
    predicted = Posting(id="1", title="A", salary_min=100000, salary_max=120000, salary_is_predicted=True)
    assert normalize_salary_to_annual(predicted, "USD") == (None, None)

    hourly = Posting(id="2", title="B", salary_min=50, salary_max=70, salary_is_predicted=False)
    annual_h, note_h = normalize_salary_to_annual(hourly, "USD")
    assert annual_h == 60 * 2080
    assert "hourly" in note_h

    monthly = Posting(id="3", title="C", salary_min=8000, salary_max=10000, salary_is_predicted=False)
    annual_m, note_m = normalize_salary_to_annual(monthly, "USD")
    assert annual_m == 9000 * 12
    assert "monthly" in note_m


def test_compute_market_stats_excludes_outliers_and_computes_quartiles():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    postings = [
        Posting(id="1", title="DA", company="A", created=now - timedelta(days=2), salary_min=100000, salary_max=120000),
        Posting(id="2", title="DA", company="A", created=now - timedelta(days=3), salary_min=110000, salary_max=130000),
        Posting(id="3", title="DA", company="B", created=now - timedelta(days=10), salary_min=120000, salary_max=140000),
        Posting(id="4", title="DA", company="C", created=now - timedelta(days=20), salary_min=130000, salary_max=150000),
        Posting(id="5", title="DA", company="D", created=now - timedelta(days=40), salary_min=9000000, salary_max=9500000),
        Posting(id="6", title="DA", company="E", created=now - timedelta(days=1), salary_min=100000, salary_max=120000, salary_is_predicted=True),
    ]
    batches = [
        BatchAnalysis(
            items=[
                PostingSkills(posting_id="1", skills=["postgres", "PostgreSQL", "SQL"]),
                PostingSkills(posting_id="2", skills=["SQL", "Python"]),
                PostingSkills(posting_id="3", skills=["SQL"]),
            ]
        )
    ]

    stats = compute_market_stats(postings, batches, country_code="us", reference_now=now)
    assert stats.total_postings == 6
    assert stats.unique_employers == 5
    assert stats.top_employers[0].employer == "A"
    assert stats.top_employers[0].count == 2
    assert stats.excluded_outliers == 1
    assert stats.disclosed_salary_count == 4
    assert stats.salary_median == 125000.0
    assert stats.top_skills[0].skill == "SQL"
    assert stats.top_skills[0].count == 3  # counted once per posting


def test_confidence_thresholds_and_outlook():
    assert assign_finding_confidence(35, is_pay=False) == "High"
    assert assign_finding_confidence(35, is_pay=True, disclosure_rate=0.45) == "High"
    assert assign_finding_confidence(35, is_pay=True, disclosure_rate=0.25) == "Medium"
    assert assign_finding_confidence(35, is_pay=True, disclosure_rate=0.15) == "Low"
    assert assign_finding_confidence(15, is_pay=False) == "Medium"
    assert assign_finding_confidence(8, is_pay=False) == "Low"
    assert assign_finding_confidence(40, is_pay=False, is_limited_data=True) == "Low"

    stats = compute_market_stats([], country_code="us")
    outlook, reason = compute_hiring_outlook(stats)
    assert outlook == "Favourable"
    assert "no candidate supply data" in reason.lower()
