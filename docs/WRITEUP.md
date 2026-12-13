# Talent Market Scout — Technical Write-Up

## 1. Architecture

Talent Market Scout is built as a typed LangGraph `StateGraph` (`AgentState`) that separates **language reasoning** (handled by the LLM) from **arithmetic and policy enforcement** (handled deterministically in Python).

```mermaid
flowchart TD
    START([START]) --> intake
    intake --> route_clarity{route_clarity}
    route_clarity -->|needs_clarification & rounds < 2| clarify["clarify (interrupt)"]
    clarify -->|Command resume| intake
    route_clarity -->|clear or rounds >= 2| plan_search
    plan_search --> fetch_postings["fetch_postings (bind_tools)"]
    fetch_postings --> dedupe_filter
    dedupe_filter --> route_enough{route_enough}
    route_enough -->|postings < MIN & attempts < 2| broaden_search
    broaden_search --> fetch_postings
    route_enough -->|enough or attempts >= 2| analyse_fanout
    analyse_fanout -->|Send x N batches| analyse_batch
    analyse_batch --> merge_stats
    merge_stats --> write_brief
    write_brief --> render --> END([END])
```

- **State (`AgentState`):** Holds one field per decision (`raw_request`, `request`, `needs_clarification`, `questions`, `answers`, `clarify_rounds`, `plan`, `postings`, `fetch_attempts`, `stats`, `brief`, `brief_markdown`), with `operator.add` reducers only on `batch_results` (parallel `Send` fan-in) and `run_notes`.
- **Why Python owns the numbers:** LLMs parse ambiguous requests, plan title variants, extract skills per 25-posting batch, and write prose. Python (`stats.py`, `skills.py`, `confidence.py`) computes medians, P25/P75 quartiles, disclosure rates, recency shares, employer concentration, and `High`/`Medium`/`Low` confidence tags so every figure traces directly to `Posting` records.

## 2. Human-in-the-Loop (HITL)

- **Conditional pause:** `route_clarity` inspects `needs_clarification` and `clarify_rounds < 2`. Clear requests (e.g., `"Data Analyst, Bangalore"`) skip `clarify` entirely. Ambiguous requests (e.g., `"Engineer, Texas"`) pause in `clarify_node` via `interrupt({"questions": questions})`.
- **Thread persistence & resume:** The graph compiles with `MemorySaver` (configured with `JsonPlusSerializer(allowed_msgpack_modules=...)` for `scout.schemas` models). Resuming passes `Command(resume=answers)` with the exact same `thread_id`.
- **Re-execution gotcha:** On resume, LangGraph re-executes `clarify_node` from the top before returning the resume value from `interrupt()`. Keeping `clarify_node` free of LLM or API side effects before `interrupt()` prevents duplicate calls. If answers remain vague, `intake` asks once more (round 2) and then proceeds with a logged assumption.

## 3. Failure Modes & Honest Limitations

- **Predicted and missing salaries:** Adzuna often omits pay (especially in India) or returns ML-estimated `salary_is_predicted` values. We exclude predicted salaries from pay statistics and mark `salary_band` as `"insufficient data"` when `disclosed_salary_count == 0`.
- **Truncated descriptions & coverage:** Trimming descriptions to 600 characters keeps token cost low but can miss skills listed late in long job specs. Adzuna coverage also varies by geography and excludes unindexed direct-apply boards.
- **Title-matching misses:** `dedupe_filter` uses normalized token matching against `SearchPlan.title_variants`, which can drop relevant niche titles that use non-standard wording.
- **Demand-side outlook proxy:** Adzuna has no candidate-supply data. `hiring_outlook` (`Favourable` / `Competitive` / `Hard to fill`) is explicitly documented as a demand-side heuristic based on posting volume, employer concentration, recency, and skill density.
- **In-memory checkpointer & free-tier limits:** `MemorySaver` loses paused threads on server restart, and free-tier Gemini/Adzuna keys enforce strict RPM/daily quotas (mitigated via SHA-256 disk caching and fixture replay).

## 4. What's Next

- Swap `MemorySaver` for a persistent checkpointer (`SqliteSaver` or `PostgresSaver`) and add a LangGraph `Store` for user currency/market preferences.
- Add additional job-board sources (e.g., Greenhouse/Lever feeds) and supply-side benchmarks.
- Build a labelled evaluation dataset to measure skill-extraction precision/recall and title-relevance filtering accuracy.
