"""Runtime configuration and startup validation for Talent Market Scout."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "cache"
FIXTURES_DIR = PROJECT_ROOT / "fixtures"

SUPPORTED_ADZUNA_COUNTRIES: frozenset[str] = frozenset(
    {
        "at",
        "au",
        "be",
        "br",
        "ca",
        "ch",
        "de",
        "es",
        "fr",
        "gb",
        "in",
        "it",
        "mx",
        "nl",
        "nz",
        "pl",
        "ru",
        "sg",
        "us",
        "za",
    }
)


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Typed runtime settings loaded from environment variables."""

    jobs_provider: str
    adzuna_app_id: str
    adzuna_app_key: str
    llm_provider: str
    llm_model: str
    fallback_provider: str
    fallback_model: str
    google_api_key: str
    groq_api_key: str
    max_postings: int
    min_postings: int
    max_llm_calls: int
    use_fixtures: bool


def get_settings() -> Settings:
    """Load settings from `.env` and current process environment."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings(
        jobs_provider=os.getenv("JOBS_PROVIDER", "adzuna").strip().lower(),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
        llm_provider=os.getenv("LLM_PROVIDER", "google").strip().lower(),
        llm_model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip(),
        fallback_provider=os.getenv("FALLBACK_PROVIDER", "groq").strip().lower(),
        fallback_model=os.getenv("FALLBACK_MODEL", "qwen/qwen3.8-27b").strip(),
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        max_postings=int(os.getenv("MAX_POSTINGS", "150")),
        min_postings=int(os.getenv("MIN_POSTINGS", "30")),
        max_llm_calls=int(os.getenv("MAX_LLM_CALLS", "20")),
        use_fixtures=_as_bool(os.getenv("USE_FIXTURES"), default=False),
    )


def validate_startup_config(settings: Settings | None = None) -> Settings:
    """Fail fast with an actionable error message when required keys are missing."""
    cfg = settings or get_settings()
    missing: list[str] = []

    if not cfg.use_fixtures and cfg.jobs_provider == "adzuna":
        if not cfg.adzuna_app_id:
            missing.append("ADZUNA_APP_ID")
        if not cfg.adzuna_app_key:
            missing.append("ADZUNA_APP_KEY")

    if cfg.llm_provider == "google" and not cfg.google_api_key:
        missing.append("GOOGLE_API_KEY")
    elif cfg.llm_provider == "groq" and not cfg.groq_api_key:
        missing.append("GROQ_API_KEY")

    if missing:
        keys = ", ".join(missing)
        raise RuntimeError(
            f"Missing required environment variable(s): {keys}. "
            "Set them in .env, or set USE_FIXTURES=true and LLM_PROVIDER=fake for offline mode."
        )
    return cfg
