# Talent Market Scout Agent

A LangGraph agent that turns a hiring request (e.g., `"Data Analyst, Bangalore"` or `"Engineer, Texas"`) into an evidence-backed talent market brief (validated JSON + Markdown) using the Adzuna Jobs API and deterministic Python analytics.

## Features
- **Human-in-the-Loop Clarification (`interrupt` / `Command(resume=...)`):** Skips pauses for clear requests and pauses up to 2 rounds on the same `thread_id` (`MemorySaver`) for ambiguous requests.
- **Tool-Bound Job Collection:** Binds `@tool search_jobs` to the chat model with `tenacity` retries, SHA-256 disk caching (`cache/`), structured error handling, and offline fixture replay (`fixtures/`).
- **Parallel Batch Skill Extraction (`Send`):** Fans out postings in batches of 25, merges skill aliases (e.g., `postgres`/`psql` → `PostgreSQL`), and computes all demand, employer, recency, and compensation numbers deterministically in Python.
- **Grounded Market Brief:** Enforces code-assigned confidence tags (`High` / `Medium` / `Low`), treats predicted salaries as non-disclosed, and outputs validated Pydantic JSON + Markdown.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps -e .
cp .env.example .env
```

Fill in `.env` with your keys (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `GOOGLE_API_KEY`, and optional `GROQ_API_KEY`), or run offline using recorded/synthetic fixtures (`USE_FIXTURES=true`, `LLM_PROVIDER=fake`).

## Running

### CLI
```powershell
# Live mode (requires keys in .env)
python -m scout "Data Analyst, Bangalore" --out-dir outputs/bangalore

# Offline fixture mode
python -m scout "Data Analyst, Bangalore" --fixtures --fake-llm
python -m scout "Engineer, Texas" --fixtures --fake-llm
```

### Streamlit UI
```powershell
streamlit run app.py
```

### Tests
```powershell
pytest -v
```

## Sample Outputs
Pre-generated sample runs live under `samples/`:
- [samples/clear_data_analyst_bangalore/](file:///c:/Users/yannu/OneDrive/Hitesh_Choudhary/Company%20Projects/talent-scout/samples/clear_data_analyst_bangalore/brief.md)
- [samples/ambiguous_engineer_texas/](file:///c:/Users/yannu/OneDrive/Hitesh_Choudhary/Company%20Projects/talent-scout/samples/ambiguous_engineer_texas/brief.md)

## Known Limitations
- `MemorySaver` stores checkpoints in RAM only; restarting the process clears active threads.
- Adzuna provides demand-side job postings only (no candidate supply data); `hiring_outlook` is a transparent demand-side heuristic.
- Adzuna descriptions are truncated (~600 chars) and salary disclosure varies significantly by country (especially India, where predicted salaries are excluded from pay stats).
