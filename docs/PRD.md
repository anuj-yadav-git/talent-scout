# PRD: Talent Market Scout Agent

> Paste this file into your repo as `docs/PRD.md` (do NOT commit the Joveo assessment PDF itself) and tell Cursor: "Read docs/PRD.md and follow it. Build one milestone at a time."

---

## 1. Summary

A LangGraph agent that takes a hiring request (e.g. "Data Analyst, Bangalore"), asks the user clarifying questions only when needed (human-in-the-loop pause), pulls real job postings from the Adzuna API via a LangChain tool, analyses demand / pay / skills, and outputs an evidence-backed market brief as validated JSON plus Markdown.

**Guiding principle:** a working core with fewer extras beats many unfinished features (the assessment says this explicitly). Build must-haves first, then add extras only if time remains.

## 2. Goals and non-goals

**Goals**
- Meet every MUST-HAVE in the assessment (section 3).
- Every number in the brief traces back to real postings.
- Run end to end for roughly zero rupees during development and a few cents in demos.
- Be fully explainable in the live interview: you must understand every node, edge, and schema.

**Non-goals**
- No scraping. No paid labour-market products as the core.
- No auth, database, or multi-user support.
- No fancy chat UI. A small Streamlit page is enough.

## 3. Requirement checklist (maps to the assessment)

| # | Requirement | Priority | Where it lives |
|---|---|---|---|
| 1 | LangGraph `StateGraph` with typed state | MUST | `state.py`, `graph.py` |
| 2 | Pause with `interrupt()`, resume with `Command(resume=...)` | MUST | `nodes/clarify.py` |
| 3 | Checkpointer (`MemorySaver`), resume on same `thread_id` | MUST | `graph.py` |
| 4 | Conditional edges: clarify-or-skip, enough-postings-or-refetch | MUST | `graph.py` routers |
| 5 | Jobs API as `@tool`, bound to the model (`bind_tools`) | MUST | `tools.py`, `nodes/fetch.py` |
| 6 | Structured output via Pydantic (`with_structured_output`) | MUST | `schemas.py` |
| 7 | Edge cases: >200 postings, few postings, vague answers, missing salary, API errors | MUST | see section 9 |
| 8 | Minimal web UI that handles the pause | RECOMMENDED | `app.py` (Streamlit) |
| 9 | Deployed link | RECOMMENDED | Streamlit Community Cloud (free) |
| 10 | Second pause: approve/edit search plan | RECOMMENDED | `nodes/plan.py` |
| 11 | Parallel batch analysis with `Send` | RECOMMENDED | `nodes/analyse.py` |
| 12 | Retry / fallback model on malformed output | RECOMMENDED | `llm.py` |
| 13 | Long-term memory via LangGraph Store (e.g. currency preference) | BONUS | last, only if time |

**Suggested scope:** MUST + 8 + 11 + 12 + 10. Skip 13 unless everything else is done. Deploy (9) only if it takes under an hour.

## 4. Cost plan (keep it near zero)

You already pay for Cursor, which covers the *coding assistance*. The agent's own LLM calls are a separate cost. Here is how to keep that tiny.

**Design choices that cut LLM cost**
1. **Do the maths in Python, not the LLM.** Salary median, quartiles, disclosure share, posting counts, recency, and top employers are computed deterministically with pandas/`statistics`. The LLM never does arithmetic. This also makes "every number traces back to real postings" true by construction.
2. **LLM is used only for:** parsing the request / detecting ambiguity, planning the search, extracting skills per posting (batched), and writing the brief. Roughly 8–12 calls per run.
3. **Cap postings per run** at around 150 by default (configurable). Truncate descriptions to about 600 characters. A run should use well under 100k tokens.
4. **Batch skill extraction**: about 25 postings per call, returning a compact JSON list. Do alias merging (Postgres/PostgreSQL) with a small Python dict first, LLM second.
5. **Record and replay.** Save raw Adzuna responses to `fixtures/` on the first run. Develop and test against fixtures so you do not burn API quota or LLM tokens while iterating.
6. **Use a `FakeListChatModel`/stub** for unit tests of routing logic. Routing needs no real LLM.

**Provider options (check current limits yourself, they change often)**
- **Recommended default: Gemini via Google AI Studio free tier** using a small "Flash"/"Flash-Lite" class model (`langchain-google-genai`). Free tier is rate-limited per minute and per day, and free-tier content may be used by Google to improve products, which is fine here because the data is public job ads. Look at your AI Studio rate-limit page for the exact numbers today.
- **Backup: Groq free tier** (OpenAI-compatible, fast, small daily limits) or another free-tier provider.
- **If you hit limits:** put $2–5 of credit on any cheap small model (e.g. a "mini"/"flash-lite" class model). With the design above, a full run should cost a few cents, so the whole project, including all test runs and demo recordings, should stay in the low single-digit dollars at most.

**Make the model swappable**: one `llm.py` that reads `LLM_PROVIDER` and `LLM_MODEL` from `.env` and returns a LangChain chat model. Then switching providers is a one-line change, and it doubles as your "fallback model" feature (item 12).

**Budget guardrail:** add `MAX_POSTINGS`, `MAX_LLM_CALLS` env vars and log token usage per run into the run notes.

**Jobs API:** Adzuna has a free key (register at developer.adzuna.com). It is rate limited, so cache responses on disk and respect delays. Note: Adzuna covers many countries including India (`in`), but salary data is sparser there and some salaries are *predicted* (there is a `salary_is_predicted` flag). Treat predicted salaries as non-disclosed, and say so in the brief. For richer pay data in demos, `us` or `gb` work better; keep Bangalore for the sample run since the assessment suggests it, and let the brief honestly report low disclosure.

## 5. Tech stack

- Python 3.11+, `uv` or `venv`
- `langgraph`, `langchain`, `langchain-core`, `langchain-google-genai` (plus `langchain-openai`/`langchain-groq` optional)
- `pydantic` v2, `httpx` (or `requests`), `tenacity` (retries), `pandas` (optional), `python-dotenv`
- `streamlit` for the UI
- `pytest` for routing/stats tests

## 6. Architecture

### 6.1 Graph flow

```
START -> intake -> [route_clarity]
            clear?   -> plan_search
            unclear? -> clarify (interrupt) -> intake_update -> plan_search
plan_search -> (optional) approve_plan (interrupt #2) -> fetch_postings
fetch_postings -> dedupe_filter -> [route_enough]
            enough?          -> analyse_fanout
            too few & retry<2 -> broaden_search -> fetch_postings
            too few & retry>=2 -> analyse_fanout (note "limited data" in run notes)
analyse_fanout -> Send(batch_i) x N -> analyse_batch -> merge_stats
merge_stats -> write_brief -> render -> END
```

### 6.2 State (typed, explain every field in the interview)

```python
class AgentState(TypedDict, total=False):
    # input
    raw_request: str                       # what the user typed
    request: HiringRequest                 # parsed: role, location, country, seniority, remote, currency
    # clarification (HITL)
    needs_clarification: bool
    questions: list[str]                   # 1-3 questions shown to user
    answers: list[str]                     # user's answers
    clarify_rounds: int                    # cap at 2 to avoid loops on vague answers
    # planning
    plan: SearchPlan                       # title variants, location, max_days_old, target_n
    plan_approved: bool
    # gathering
    postings: list[Posting]                # deduped, normalised
    fetch_attempts: int                    # 0..2 retries used
    # analysis
    batch_results: Annotated[list[BatchAnalysis], operator.add]   # reducer for Send fan-in
    stats: MarketStats                     # computed deterministically
    # output
    brief: MarketBrief
    brief_markdown: str
    run_notes: Annotated[list[str], operator.add]   # assumptions, errors, retries
```

Why it is structured this way (use in write-up): small typed state, one field per decision, reducers only where parallel branches write.

### 6.3 Nodes

| Node | Type | What it does |
|---|---|---|
| `intake` | LLM (structured) | Parse the raw request into `HiringRequest` plus `ambiguities: list[str]` and a `is_clear` flag. If this is a re-entry after answers, merge answers. |
| `clarify` | HITL | `answers = interrupt({"questions": questions})`. Resume with `Command(resume=[...])`. |
| `plan_search` | LLM (structured) | Produce `SearchPlan`: 2–4 title variants, location, `max_days_old` (e.g. 30), `target_postings`. |
| `approve_plan` (optional) | HITL | Second `interrupt` showing the plan; user approves or edits. |
| `fetch_postings` | LLM + tool | Model bound to `search_jobs` via `bind_tools`; it chooses title variants/pages to call. Loop through `ToolNode` or a small manual loop with a max of ~6 tool calls. Handles errors. |
| `dedupe_filter` | Python | Dedupe by `id`, then by normalised (title, company, location). Relevance filter: keep postings whose title matches plan title variants (fuzzy). Record dropped counts. |
| `broaden_search` | Python/LLM | Step 1: widen date range to 90 days; step 2: add more title variants or widen location (city to state/region). Increment `fetch_attempts`. Append run note. |
| `analyse_fanout` | Router | Splits postings into batches of ~25 and returns `[Send("analyse_batch", {...})]`. If more than 200 postings, cap or sample and note it. |
| `analyse_batch` | LLM (structured) | Per posting: extract skills (canonical names), seniority hint. Returns `BatchAnalysis`. |
| `merge_stats` | Python | Skill counts (once per posting, alias-merged), salary stats, employer counts, recency. Produces `MarketStats`. |
| `write_brief` | LLM (structured) | Takes `MarketStats` plus the request and writes `MarketBrief`. Python validates that cited numbers equal `stats`. |
| `render` | Python | Pydantic -> Markdown and JSON files. |

### 6.4 Routers (the two required decisions)

```python
def route_clarity(state) -> Literal["clarify", "plan_search"]:
    if state["needs_clarification"] and state.get("clarify_rounds", 0) < 2:
        return "clarify"
    return "plan_search"   # if still vague after 2 rounds, proceed with assumptions logged

def route_enough(state) -> Literal["analyse_fanout", "broaden_search"]:
    enough = len(state["postings"]) >= MIN_POSTINGS    # e.g. 30
    if enough or state.get("fetch_attempts", 0) >= 2:
        return "analyse_fanout"
    return "broaden_search"
```

`MIN_POSTINGS` is configurable (suggest 30, and note niche roles will often fall below it).

### 6.5 HITL details (this is a headline evaluation area)

- Compile with `checkpointer=MemorySaver()`.
- Invoke with `config={"configurable": {"thread_id": "<uuid>"}}`.
- When the graph hits `interrupt()`, `graph.invoke` returns with an `__interrupt__` payload. Show the questions in the UI.
- Resume: `graph.invoke(Command(resume=answers), config)` using the **same thread_id**.
- Important gotcha: code in a node runs again from the top of that node on resume, so keep side effects (LLM calls, API calls) out of the node before `interrupt()`. Put the interrupt in its own small node.
- Vague answers: if the answer does not resolve the ambiguity, ask once more (round 2), then proceed with a logged assumption.

## 7. Tool and data design

### 7.1 `search_jobs` tool

```python
@tool
def search_jobs(what: str, where: str, country: str = "gb", max_days_old: int = 30,
                page: int = 1, results_per_page: int = 50) -> dict: ...
```

- Calls Adzuna `GET /v1/api/jobs/{country}/search/{page}` with `app_id`, `app_key`, `what`, `where`, `max_days_old`, `results_per_page`. Verify parameter names against the official docs before coding.
- Retries with `tenacity` (exponential backoff on 429/5xx/timeouts), returns a **structured error object** rather than raising, so the agent can continue and log it.
- Disk cache keyed by query params (huge cost and quota saver).
- Return trimmed fields only: `id, title, company, location, created, salary_min, salary_max, salary_is_predicted, description (truncated), url`.

### 7.2 Pydantic schemas (`schemas.py`)

```python
class HiringRequest(BaseModel):
    role: str; location: str; country_code: str | None
    seniority: str | None; remote_pref: Literal["remote","onsite","hybrid","any"] = "any"
    currency: str | None

class ClarityCheck(BaseModel):
    is_clear: bool
    ambiguities: list[str]
    questions: list[str] = Field(max_length=3)

class SearchPlan(BaseModel):
    title_variants: list[str]; location: str; country_code: str
    max_days_old: int; target_postings: int

class Posting(BaseModel):
    id: str; title: str; company: str | None; location: str | None
    created: datetime | None
    salary_min: float | None; salary_max: float | None; salary_is_predicted: bool = False
    description: str; url: str | None

class BatchAnalysis(BaseModel):
    items: list[PostingSkills]   # posting_id, skills: list[str]

class Insight(BaseModel):
    statement: str
    confidence: Literal["High","Medium","Low"]
    n_postings: int
    evidence: str             # which stat backs it

class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str          # e.g. "INR 8-12 LPA", must derive from stats
    top_skills: list[str]

class MarketBrief(BaseModel):
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable","Competitive","Hard to fill"]
    outlook_reason: str
    run_notes: RunNotes       # questions asked, answers, postings analysed, assumptions
```

Use `llm.with_structured_output(Model)` everywhere. Wrap in a retry: on `ValidationError`, retry once with the error message appended, then fall back to the backup model.

## 8. Analysis rules (deterministic, explain these in the write-up)

**Demand and volume:** count of relevant postings after dedupe, share posted within the last 7 and 30 days, top 5 employers with counts. Also unique employer count (concentration).

**Compensation:**
- Use only postings with real (non-predicted) salary. Midpoint = (min+max)/2 if both exist else whichever exists.
- Normalise to **one currency and one period (annual)**. Detect hourly/monthly values by magnitude heuristics (e.g. under about 500 treated as hourly, x2080; sanity bounds per currency) and log what you converted. Exclude and log obvious outliers (e.g. outside 1st/99th percentile, or IQR fences).
- Report median, 25th–75th percentile (middle 50%), and **disclosure rate** = postings with usable salary / total relevant postings. If below about 20%, mark pay insights Low.

**Skills:**
- Canonicalise via an alias dict (postgres/postgresql/psql -> PostgreSQL, powerbi/power bi -> Power BI, etc.) plus lowercase/strip punctuation.
- Count each skill **once per posting** (set per posting).
- Report top 10 with `count` and `% of postings`.

**Confidence thresholds (you set and justify these; suggested default):**

| Tag | Rule |
|---|---|
| High | n >= 30 postings behind the finding AND (for pay) disclosure >= 40% |
| Medium | n between 10 and 29, or high n but pay disclosure 20–39% |
| Low | n < 10, or pay disclosure < 20%, or sampled/limited-data run |

Put these in one `confidence.py` so they are testable. The LLM may *explain* a tag but Python *assigns* it.

**Hiring outlook (give the LLM a rule-based hint, then let it justify):**
- Compute simple signals: postings per unique employer, share of postings repeated by the same employer, recency, skill-requirement intensity (average skills per posting), pay premium vs overall median if available.
- Example heuristic: many employers + wide pay spread + heavy skill demands -> Competitive; few postings and concentrated employers -> Favourable; high volume, short recency, high skill requirements, rising pay -> Hard to fill. State plainly in the write-up that this is a heuristic proxy, since the API has no supply-side (candidate) data. That honesty is worth marks.

## 9. Edge cases and expected behaviour

| Case | Expected behaviour |
|---|---|
| >200 postings | Batch at ~25 per call with `Send`; cap at `MAX_POSTINGS`, note any sampling in run notes. |
| Very few postings / niche role | Broaden up to 2 times (date range, then title variants/location), then continue and say "limited data" in summary; confidence mostly Low. |
| Vague request ("Engineer, Texas") | Pause; ask 1–3 questions (engineering discipline; whole state vs city; seniority). |
| Vague answer to clarification | One more round; then proceed with an explicit logged assumption. |
| No salary data at all | Brief says pay is unavailable, salary band recommendation marked as "insufficient data", no invented numbers. |
| Mixed hourly/annual salaries | Normalise to annual; log conversions; exclude outliers. |
| API 429 / timeout / 5xx | Backoff retries, then return an error object; continue with partial data and log it. Never crash. |
| Malformed LLM output | Retry with error feedback, then fallback model, then degrade gracefully (skip that batch, log it). |
| API key missing | Fail fast with a clear message at startup. |
| Unsupported country in Adzuna | Detect in intake, tell user, ask for a supported alternative or proceed with nearest. |

## 10. UI (minimal)

Streamlit app (`app.py`):
1. Text input for the hiring request, Run button.
2. Stores `thread_id` in `st.session_state`.
3. If the result contains `__interrupt__`, render the questions with inputs and a Submit button that resumes via `Command(resume=...)`.
4. Show progress (status messages from run notes), then the Markdown brief, with a download button for JSON and Markdown.
5. Also provide a CLI (`python -m scout "Data Analyst, Bangalore"`) so the interviewer can run it either way.

Deploy on Streamlit Community Cloud (free) with API keys in its secrets. Note that `MemorySaver` is in-memory, which is fine for a demo, and mention this limitation in the write-up.

## 11. Repository layout

```
talent-scout/
├─ README.md
├─ .env.example            # ADZUNA_APP_ID, ADZUNA_APP_KEY, LLM_PROVIDER, LLM_MODEL, GOOGLE_API_KEY, FALLBACK_MODEL, MAX_POSTINGS
├─ .gitignore              # .env, .venv, cache/, __pycache__, *.pdf
├─ requirements.txt (or pyproject.toml)
├─ app.py                  # Streamlit UI
├─ src/scout/
│  ├─ state.py   schemas.py   llm.py   tools.py   graph.py
│  ├─ stats.py   confidence.py   skills.py   render.py
│  └─ nodes/ intake.py clarify.py plan.py fetch.py dedupe.py broaden.py analyse.py brief.py
├─ tests/                  # routers, stats, salary normalisation, skill merging
├─ fixtures/               # recorded Adzuna responses
├─ samples/
│  ├─ clear_data_analyst_bangalore/   (brief.json, brief.md, questions.md)
│  └─ ambiguous_engineer_texas/       (brief.json, brief.md, questions.md)
└─ docs/ PRD.md, WRITEUP.md
```

## 12. Build plan with Cursor (3 days)

Work milestone by milestone. After each, run it, commit with a meaningful message, and read the code until you can explain it.

**Day 1: skeleton end to end**
1. Scaffold the repo, `.env.example`, `.gitignore`, `llm.py` (provider switch).
2. `schemas.py` and `state.py`.
3. `tools.py`: `search_jobs` with caching, retries, error object. Run it once, save fixtures.
4. `graph.py` with nodes stubbed; `route_clarity` and `route_enough` wired; `MemorySaver`.
5. Real `intake` + `clarify` with `interrupt()`; test pause/resume in a CLI script using the same `thread_id`.
6. `fetch_postings` with `bind_tools` and a real fetch plus dedupe.
**Exit check:** "Engineer, Texas" pauses and resumes; "Data Analyst, Bangalore" skips the pause and fetches postings.

**Day 2: analysis and brief**
1. `stats.py` (salary normalisation, medians/quartiles, disclosure, employers, recency) with tests.
2. `analyse_batch` + `Send` fan-out + `merge_stats` + alias merging.
3. `write_brief` with structured output, validation, retry/fallback.
4. `broaden_search` loop with max 2 retries; `confidence.py`; outlook heuristic.
5. `render.py` to Markdown and JSON.
**Exit check:** full brief on fixtures; every number in the brief matches `stats`.

**Day 3: finish and submit**
1. Edge cases from section 9 (simulate 429s, empty results, no salary, 300 postings).
2. Streamlit UI (and optional second pause if time).
3. Generate the two sample runs into `samples/`.
4. README (what it does, setup, run, limitations), 1-page write-up, record the demo (2–3 min).
5. Final check: no secrets in git history, assessment PDF not committed, repo public.

**Cut order if time is short:** deployment -> second pause -> long-term memory -> UI polish. Never cut: tests for routers/stats, the two samples, the write-up honesty section.

## 13. Cursor prompting tips

- Give Cursor this PRD plus one milestone at a time, e.g. "Implement Day 1 steps 1–3 only. Do not touch other files."
- Ask it to explain after each step: "Explain this node and why the router returns what it does, in 5 sentences." Your interview depends on this.
- Pin the LangGraph version in `requirements.txt` and tell Cursor to follow the **installed version's** docs for `interrupt`, `Command`, `Send`; LangGraph APIs shift between versions. If Cursor writes outdated code (e.g. old `NodeInterrupt`), paste the current docs snippet into the chat.
- Use Cursor's agent for boilerplate and tests; hand-write or at least line-by-line review `graph.py`, the routers, and `stats.py`.

## 14. Acceptance criteria

- [ ] `StateGraph` with typed state; each field explainable
- [ ] Clear request skips the pause; ambiguous request pauses, resumes on same thread, answers land in state
- [ ] Both conditional edges implemented; broaden runs at most twice, then proceeds with a note
- [ ] `search_jobs` is a `@tool`, bound to the model, with caching, retries and error handling
- [ ] Brief produced via Pydantic structured output; JSON and Markdown both written
- [ ] Each insight has confidence tag plus `n_postings`; thresholds documented and implemented in code
- [ ] Exactly one hiring outlook with a one-line reason
- [ ] Run notes list questions, answers, postings analysed, assumptions, retries, errors
- [ ] >200 postings handled via batches; no crash on empty results, no salary data, or API failure
- [ ] Tests pass for routers, salary normalisation, skill merging, confidence tags
- [ ] `samples/` has both runs; README, `.env.example`, write-up, demo link ready
- [ ] No keys in repo or history; assessment PDF not committed; repo public

## 15. Write-up outline (1 page)

1. **Architecture:** graph diagram, state fields, why LLM handles language tasks and Python handles numbers.
2. **Human-in-the-loop:** where pauses happen, how `interrupt` + checkpointer + `thread_id` resume works, the re-execution gotcha.
3. **Failure modes (be honest):** predicted/missing salaries (esp. India), Adzuna coverage and truncated descriptions, title-matching misses, skill extraction errors, outlook is a demand-side heuristic with no candidate-supply data, in-memory checkpointer lost on restart, free-tier rate limits.
4. **What's next:** more job sources, persistent checkpointer (SQLite/Postgres), LangGraph Store for preferences, evaluation set with labelled postings, better relevance classification, supply-side data.

## 16. Interview prep (they will run it live on a role you do not know)

- Be able to draw the graph from memory and justify each edge.
- Know what happens on resume (what re-runs, why `thread_id` matters).
- Know exactly how each number in the brief is computed.
- Have fixtures cached, but also test one live run on a fresh query beforehand so you know how the API behaves.
- Keep your free-tier limits in mind: do not run many back-to-back live demos right before the interview.
