"""Adzuna job search tool with disk caching, retries, fixture replay, and structured errors."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

import httpx
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from scout.config import (
    CACHE_DIR,
    FIXTURES_DIR,
    SUPPORTED_ADZUNA_COUNTRIES,
    get_settings,
)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
REMOTIVE_BASE_URL = "https://remotive.com/api/remote-jobs"
MAX_DESCRIPTION_CHARS = 600


class _TransientAdzunaError(Exception):
    """Internal exception used to trigger tenacity retries on 429/5xx/timeouts."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _make_cache_key(
    provider: str,
    what: str,
    where: str,
    country: str,
    max_days_old: int,
    page: int,
    results_per_page: int,
) -> str:
    canonical = json.dumps(
        {
            "provider": provider.strip().lower(),
            "what": what.strip().lower(),
            "where": where.strip().lower(),
            "country": country.strip().lower(),
            "max_days_old": int(max_days_old),
            "page": int(page),
            "results_per_page": int(results_per_page),
        },
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _parse_predicted_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


def _trim_posting(raw: dict[str, Any]) -> dict[str, Any]:
    company_obj = raw.get("company")
    company_name = (
        company_obj.get("display_name")
        if isinstance(company_obj, dict)
        else company_obj
    )
    location_obj = raw.get("location")
    location_name = (
        location_obj.get("display_name")
        if isinstance(location_obj, dict)
        else location_obj
    )
    description = (raw.get("description") or "").strip()
    if len(description) > MAX_DESCRIPTION_CHARS:
        description = description[:MAX_DESCRIPTION_CHARS].rstrip() + "..."

    return {
        "id": str(raw.get("id", "")),
        "title": (raw.get("title") or "").strip(),
        "company": company_name,
        "location": location_name,
        "created": raw.get("created"),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": _parse_predicted_flag(raw.get("salary_is_predicted", False)),
        "description": description,
        "url": raw.get("redirect_url") or raw.get("url"),
    }


def _trim_remotive_posting(raw: dict[str, Any]) -> dict[str, Any]:
    raw_desc = re.sub(r"<[^>]+>", " ", raw.get("description") or "")
    description = re.sub(r"\s+", " ", raw_desc).strip()
    if len(description) > MAX_DESCRIPTION_CHARS:
        description = description[:MAX_DESCRIPTION_CHARS].rstrip() + "..."

    return {
        "id": f"remotive-{raw.get('id', '')}",
        "title": (raw.get("title") or "").strip(),
        "company": raw.get("company_name"),
        "location": raw.get("candidate_required_location") or "Remote",
        "created": raw.get("publication_date"),
        "salary_min": None,
        "salary_max": None,
        "salary_is_predicted": False,
        "description": description,
        "url": raw.get("url"),
    }


def _select_fixture_file(what: str, where: str, country: str) -> Path | None:
    what_l = what.lower()
    where_l = where.lower()
    country_l = country.lower()

    if country_l == "in" or "bangalore" in where_l or "bengaluru" in where_l or "analyst" in what_l:
        candidate = FIXTURES_DIR / "data_analyst_bangalore.json"
        if candidate.exists():
            return candidate
    if country_l == "us" or "texas" in where_l or "engineer" in what_l:
        candidate = FIXTURES_DIR / "engineer_texas.json"
        if candidate.exists():
            return candidate
    return None


def _read_fixture(
    what: str,
    where: str,
    country: str,
    page: int,
    results_per_page: int,
) -> dict[str, Any]:
    fixture_path = _select_fixture_file(what, where, country)
    if fixture_path is None:
        return {
            "ok": True,
            "source": "fixture",
            "count": 0,
            "page": page,
            "results": [],
        }

    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    all_raw = payload.get("results", [])
    start = max(0, (page - 1) * results_per_page)
    end = start + results_per_page
    trimmed = [_trim_posting(item) for item in all_raw[start:end]]
    return {
        "ok": True,
        "source": "fixture",
        "count": payload.get("count", len(all_raw)),
        "page": page,
        "results": trimmed,
    }


@retry(
    retry=retry_if_exception_type(_TransientAdzunaError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
    reraise=True,
)
def _request_adzuna_with_retry(
    url: str,
    params: dict[str, Any],
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    owns_client = client is None
    http_client = client or httpx.Client(timeout=15.0)
    try:
        response = http_client.get(url, params=params)
        if response.status_code == 429 or response.status_code >= 500:
            raise _TransientAdzunaError(
                f"Adzuna HTTP {response.status_code}",
                status_code=response.status_code,
            )
        if response.status_code >= 400:
            return {
                "ok": False,
                "error": f"Adzuna client error HTTP {response.status_code}: {response.text[:200]}",
                "status_code": response.status_code,
                "results": [],
            }
        return {"ok": True, "payload": response.json()}
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise _TransientAdzunaError(f"Adzuna network error: {exc}") from exc
    finally:
        if owns_client:
            http_client.close()


def execute_search_jobs(
    what: str,
    where: str,
    country: str = "gb",
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Core implementation of search_jobs (callable directly in tests or via @tool)."""
    cfg = get_settings()
    country_code = country.strip().lower()

    if cfg.jobs_provider == "adzuna" and country_code not in SUPPORTED_ADZUNA_COUNTRIES:
        return {
            "ok": False,
            "error": (
                f"Unsupported Adzuna country '{country_code}'. "
                f"Supported codes: {', '.join(sorted(SUPPORTED_ADZUNA_COUNTRIES))}."
            ),
            "status_code": 400,
            "results": [],
        }

    cache_key = _make_cache_key(
        cfg.jobs_provider, what, where, country_code, max_days_old, page, results_per_page
    )
    cache_file = CACHE_DIR / f"{cache_key}.json"

    if cfg.use_fixtures:
        result = _read_fixture(what, where, country_code, page, results_per_page)
        return result

    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["source"] = "cache"
        return cached

    if cfg.jobs_provider == "remotive":
        url = REMOTIVE_BASE_URL
        params: dict[str, Any] = {"search": what, "limit": int(results_per_page)}
        try:
            raw_resp = _request_adzuna_with_retry(url, params, client=client)
        except _TransientAdzunaError as exc:
            return {
                "ok": False,
                "error": str(exc),
                "status_code": exc.status_code,
                "results": [],
            }
        except Exception as exc:  # pragma: no cover
            return {
                "ok": False,
                "error": f"Unexpected Remotive request failure: {exc}",
                "status_code": None,
                "results": [],
            }
        if not raw_resp.get("ok"):
            return raw_resp
        payload = raw_resp["payload"]
        trimmed = [_trim_remotive_posting(item) for item in payload.get("jobs", [])]
        result = {
            "ok": True,
            "source": "remotive",
            "count": payload.get("job-count", len(trimmed)),
            "page": page,
            "results": trimmed,
        }
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    if not cfg.adzuna_app_id or not cfg.adzuna_app_key:
        return {
            "ok": False,
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment.",
            "status_code": None,
            "results": [],
        }

    url = f"{ADZUNA_BASE_URL}/{country_code}/search/{int(page)}"
    params = {
        "app_id": cfg.adzuna_app_id,
        "app_key": cfg.adzuna_app_key,
        "what": what,
        "where": where,
        "max_days_old": int(max_days_old),
        "results_per_page": int(results_per_page),
        "content-type": "application/json",
    }

    try:
        raw_resp = _request_adzuna_with_retry(url, params, client=client)
    except _TransientAdzunaError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "status_code": exc.status_code,
            "results": [],
        }
    except Exception as exc:  # pragma: no cover - defensive guard
        return {
            "ok": False,
            "error": f"Unexpected Adzuna request failure: {exc}",
            "status_code": None,
            "results": [],
        }

    if not raw_resp.get("ok"):
        return raw_resp

    payload = raw_resp["payload"]
    trimmed = [_trim_posting(item) for item in payload.get("results", [])]
    result = {
        "ok": True,
        "source": "adzuna",
        "count": payload.get("count", len(trimmed)),
        "page": page,
        "results": trimmed,
    }

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


@tool
def search_jobs(
    what: str,
    where: str,
    country: str = "gb",
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> dict[str, Any]:
    """Search Adzuna job postings for a role query (`what`) and location (`where`).

    Returns trimmed posting dictionaries plus status metadata, never raising on API errors.
    """
    return execute_search_jobs(
        what=what,
        where=where,
        country=country,
        max_days_old=max_days_old,
        page=page,
        results_per_page=results_per_page,
    )
