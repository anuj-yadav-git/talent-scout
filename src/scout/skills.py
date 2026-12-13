"""Skill canonicalization, alias merging, and deterministic fallback extraction."""

from __future__ import annotations

import re
from typing import Iterable

SKILL_ALIASES: dict[str, str] = {
    "sql": "SQL",
    "mysql": "MySQL",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "python": "Python",
    "r": "R",
    "pandas": "pandas",
    "pyspark": "PySpark",
    "spark": "Spark",
    "apache spark": "Spark",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "metabase": "Metabase",
    "apache superset": "Apache Superset",
    "superset": "Apache Superset",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel vba": "Excel VBA",
    "vba": "VBA",
    "dbt": "dbt",
    "bigquery": "BigQuery",
    "big query": "BigQuery",
    "snowflake": "Snowflake",
    "hive": "Hive",
    "amplitude": "Amplitude",
    "google analytics": "Google Analytics",
    "grafana": "Grafana",
    "sap analytics cloud": "SAP Analytics Cloud",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "experimentation": "Experimentation",
    "java": "Java",
    "spring boot": "Spring Boot",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "kotlin": "Kotlin",
    "c++": "C++",
    "c#": "C#",
    ".net": ".NET",
    "ruby": "Ruby",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "react": "React",
    "reactjs": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "graphql": "GraphQL",
    "fastapi": "FastAPI",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "azure": "Azure",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "docker": "Docker",
    "terraform": "Terraform",
    "kafka": "Kafka",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "linux": "Linux",
    "git": "Git",
}

# Precompiled word-boundary patterns for deterministic extraction
_EXTRACTION_PATTERNS: list[tuple[re.Pattern[str], str]] = []
for _alias, _canonical in sorted(SKILL_ALIASES.items(), key=lambda kv: -len(kv[0])):
    # Use custom boundaries so tokens like "c++", "c#", ".net" match reliably
    _pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(_alias)}(?![A-Za-z0-9])", re.IGNORECASE)
    _EXTRACTION_PATTERNS.append((_pattern, _canonical))


def canonicalize_skill(raw: str) -> str:
    """Normalize a skill name using SKILL_ALIASES."""
    cleaned = re.sub(r"[,.;:()\[\]{}]+", " ", raw.strip()).strip()
    key = re.sub(r"\s+", " ", cleaned.lower())
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    compact = key.replace(" ", "")
    if compact in SKILL_ALIASES:
        return SKILL_ALIASES[compact]
    return cleaned


def canonicalize_skills(raw_skills: Iterable[str]) -> list[str]:
    """Canonicalize and deduplicate skills for a single posting, preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in raw_skills:
        if not item or not item.strip():
            continue
        canon = canonicalize_skill(item)
        if canon and canon not in seen:
            seen.add(canon)
            result.append(canon)
    return result


def extract_skills_deterministic(text: str) -> list[str]:
    """Extract canonical skills from posting text using alias patterns."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for pattern, canonical in _EXTRACTION_PATTERNS:
        if canonical in seen:
            continue
        if pattern.search(text):
            seen.add(canonical)
            found.append(canonical)
    return found
