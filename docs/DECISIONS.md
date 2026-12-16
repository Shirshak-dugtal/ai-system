# Technical Decisions

Short decision log explaining the main choices. Focused on what was actually built.

## 1. Excel instead of CSV
The assessment correction specified that the actual dataset is an Excel workbook. The project root contains
`AI_Intern_support_tickets.xlsx` with a single worksheet named `in`. Ingestion uses
`pandas.read_excel(..., engine="openpyxl")`, inspects all sheet names, and selects the sheet containing the
required columns rather than assuming `Sheet1`. `openpyxl` is listed in `requirements.txt`.

## 2. FastAPI
Chosen for typed request/response models, built-in Pydantic validation, automatic Swagger at `/docs`, and
`TestClient` support. Routes are thin; business logic lives in services/analytics modules.

## 3. Pydantic query intent schema
The LLM output is untrusted input. `QueryIntent`, `QueryFilter` and `MetricFilter` enforce:
- `operation` ∈ `count | list | aggregate` (with friendly aliases normalized before validation);
- `field` in `ALLOWED_FIELDS`, `operator` in `ALLOWED_OPERATORS`, `metric` in `ALLOWED_METRICS`;
- `group_by` restricted to `category`, `priority`, `status`, `agent_id`;
- `limit` between 1 and 1000; no extra keys;
- `date_range` only on `created_at` and only with known presets;
- `having` only with `aggregate` + `group_by`.

This prevents arbitrary SQL/code execution and keeps execution deterministic. Invalid LLM output is retried
once with the validation error; persistent failure returns HTTP 422.

After real-model testing with `qwen2.5:3b`, deterministic guardrails were added in
`_post_process_intent` (`app/core/query_parser.py`):
- an explicitly stated time phrase in the question (e.g. "this month") is injected as a `created_at`
  `date_range` filter if the model omitted it (any date filter the model did add is preserved);
- a raw column name placed in `metric` for a `list`/`count` intent is folded into `sort_by` or ignored;
- `having` is dropped when the question contains no numeric threshold (fixes "handled the most tickets"
  being misread as `having eq 1`; sorting + `limit` already express top/bottom N).
The prompt also gained stronger rules and extra examples for `show` → `list`, raw columns in `sort_by`,
never dropping date phrases, and `having` only for explicit numeric thresholds.

## 4. Python executes, LLM interprets
The LLM never calculates numbers. Flow:
`question → LLM JSON intent → Pydantic validation → Pandas execution → formatted answer`.
`query_executor.py` uses only allowlisted fields/metrics and returns computed values; `format_answer()`
builds text solely from those values. Unsupported/ambiguous questions fail closed with a clear 422 rather
than falling back to hardcoded answers.

## 5. SQLite
Zero-configuration, file-based storage suitable for 500 rows and simple to inspect. Table `tickets` has
`ticket_id` as primary key and indexes on category/priority/status/agent/created_at. Re-ingestion uses a
single transaction (`DELETE` + `INSERT`) and stores the workbook SHA-256 in `ingestion_meta`; unchanged
workbooks are skipped unless `force=True`. Rejected rows are reported in the ingestion summary, not dropped
silently.

## 6. Ollama
Free, local, no API keys, JSON output mode. Configuration: `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL`
(default `http://localhost:11434`), `OLLAMA_MODEL` (default `qwen2.5:3b`, configurable after `ollama list`),
`LLM_TIMEOUT_SECONDS` (default 120, to cover first-request model loading). The client is isolated in `app/core/llm.py` behind
`generate_json(system_prompt, user_prompt)` and `check_availability()`; adding another provider means adding
a client class and updating `get_llm_client()` without touching the parser or executor.

The API still starts without Ollama. `/health` reports `available`, `model_installed`,
`natural_language_query_available` and an actionable error (install/pull instructions). `/query` returns 503
`llm_unavailable`.

Verified with a real local Ollama v0.40.22 running `qwen2.5:3b`: all 15 assessment sample questions were
interpreted and answered correctly, live HTTP `POST /query` returned 200 in ~3–4s warm (5.9s after an Ollama
cold restart), and `GET /health` reported `natural_language_query_available: true`.

Requests to Ollama and the local API use `requests.Session` with `trust_env = False` so system proxy settings
cannot intercept localhost calls (observed as an issue in the build environment).

## 7. Single-command launcher (`run.py`)
Cross-platform Python script that starts `python -m uvicorn app.main:app` and
`python -m streamlit run frontend/dashboard.py` as child processes, checks ports first, waits for backend
readiness, prints URLs, and terminates both children on interruption.

- Readiness polls `GET /` using `http.client` with a 10s read timeout, not `/health`, because `/health`
  probes Ollama and can take ~4s when Ollama is absent; a 2s probe previously caused a false startup failure.
- On Windows, `SIGBREAK` is mapped to `KeyboardInterrupt` so both Ctrl+C and Ctrl+Break run the cleanup
  `finally` block. Verified: graceful exit code 0, child server stopped, port released.

## 8. Analytics and null handling
- The dataset has 173 null `resolution_time_hrs` and 173 null `customer_rating`, exactly matching the 173
  unresolved (Open/Escalated) tickets. Unresolved tickets are never treated as zero.
- `average_resolution_time` and all resolution-time metrics only consider `status == "Resolved"` rows with
  non-null values.
- `average_customer_rating` skips null ratings.
- All results are computed from the SQLite copy of the actual workbook; tests cross-check functions against
  direct Pandas calculations.

## 9. Date handling
The dataset has `created_at` but no `resolved_at`. Relative presets (`today`, `this_month`, …) use
`REFERENCE_TIME` if set, otherwise the system time; `latest_week`/`latest_month` use the dataset's maximum
`created_at`. Historical datasets therefore return zero rows for "this month" with an explanatory note
showing both the resolved window and the dataset range. `resolved in period` is approximated by `created_at`
and this limitation is documented in README and the LLM prompt context.

## 10. Anomaly rules (explainable, not ML)
- **Long resolution time:** IQR over resolved tickets: `upper = Q3 + 1.5 × IQR`; high severity above
  `Q3 + 3.0 × IQR`. Actual: Q1 6.15h, Q3 22.95h, IQR 16.8h, upper 48.15h, 21 flagged of 327.
- **Unresolved high-priority:** priority High/Critical, status != Resolved, age > 24h vs reference time
  (`as_of` configurable). Actual as of 2024-04-01: 80 flagged. Critical or age > 48h => high, else medium.
- **Long response time:** IQR over response times. Actual: upper 7.65h vs max 5.0h => 0 flagged; reported
  honestly rather than tuning thresholds to force findings.
- Multipliers and thresholds are environment-configurable and returned in `/anomalies`.

## 11. Streamlit frontend
Chosen for speed and clarity. Pages: Overview, AI Assistant, Anomaly Detection, Ticket Explorer. The frontend
contains no analytics logic — it calls the FastAPI endpoints via HTTP only and renders results/tables/charts.
Errors from the API are displayed with actionable hints (e.g., backend not running, LLM unavailable).

## 12. Testing approach
Pytest with FastAPI `TestClient`; tests use temporary SQLite databases, the actual workbook for ingestion
checks, and small generated Excel fixtures for invalid/duplicate rows (fixtures live only in tests; the app
never uses synthetic data). LLM calls are mocked through a `FakeLLM` object returning queued payloads or
exceptions, exercising schema validation, retry behavior, guardrails and API error paths without a running
LLM — currently 81 tests, all passing.
Real-LLM verification is kept separate: it was executed manually with Ollama v0.40.22 + `qwen2.5:3b` on
2026-12-15 (15/15 assessment questions correct; live HTTP endpoint checks passed; results recorded in
`PROJECT_CONTEXT.md` §9).

## 13. Scope decisions
Deliberately excluded: LangChain/RAG/embeddings/vector DBs, Docker, auth, microservices, advanced ML
anomaly detection, query history/exports (P2). Kept minimal and understandable for an intern-level
assessment and interview walkthrough.
