# PROJECT_CONTEXT.md

> Persistent memory / handover file for **AI Support Intelligence**. Read this first if you are continuing
> the project with any AI coding agent. Last updated: 2026-12-15 (after real-Ollama verification).

---

## 1. Project Overview

- **Project name:** AI Support Intelligence
- **Assessment:** DOTMappers AI Intern technical assessment (24-hour scope; intern level, no enterprise overengineering)
- **Main objective:** Ingest the provided support-ticket Excel workbook, compute real analytics, let users ask
  natural-language questions (LLM interprets, Python calculates), detect explainable anomalies, expose a REST
  API and a minimal Streamlit dashboard.
- **Required functionality:**
  - Excel ingestion of the assessment workbook into SQLite with validation and safe re-ingestion.
  - Analytics engine (counts, averages, grouped metrics, agent performance, monthly distribution).
  - Natural language query engine: Ollama -> structured JSON -> Pydantic validation -> Python/Pandas execution.
  - Anomaly detection: IQR resolution time, unresolved High/Critical age threshold, IQR response time.
  - FastAPI endpoints: `/health`, `/query`, `/anomalies`, `/tickets`, `/analytics/summary`, `/ingest`, `/docs`.
  - Streamlit dashboard: Overview, AI Assistant, Anomaly Detection, Ticket Explorer.
  - Single-command startup via `python run.py`.
  - Tests (Pytest + FastAPI TestClient, mocked Ollama), README, docs, this file.
- **Current status:** Complete and verified end to end, **including real Ollama**. Ollama was temporarily
  unavailable at the start; a project-local portable Ollama v0.40.22 was then installed under `.tools/`
  (gitignored) with `qwen2.5:3b` (1.93 GB) in `.tools/ollama-models`. All 15 assessment sample questions were
  run against the real model through the live pipeline and answered correctly; live `POST /query` returned
  HTTP 200 (~3–4s warm, 5.9s cold restart). 81 automated tests pass (mocked LLM). `python run.py` serves
  backend (HTTP 200), Swagger `/docs` (200) and Streamlit (200); graceful shutdown verified. `/query` returns
  503 `llm_unavailable` when Ollama is stopped (verified earlier).

---

## 2. Actual Dataset Information

Inspected directly before writing ingestion code. Never modify or replace the workbook.

- **Original file:** `AI_Intern_support_tickets.xlsx` (project root). The assessment prompt mentioned
  `support_tickets.xlsx`/CSV originally, but the actual provided file is this Excel workbook.
- **Excel engine:** `openpyxl`.
- **Worksheets found:** `['in']` — a single sheet named `in` (not `Sheet1`). Sheet selection logic inspects
  all sheets and picks the one with the required columns, so other workbooks still work.
- **Records inspected:** 500 data rows, 10 columns.
- **Actual column names:** `ticket_id`, `created_at`, `category`, `priority`, `status`,
  `response_time_hrs`, `resolution_time_hrs`, `agent_id`, `customer_rating`, `issue_summary`.
- **Column normalization performed:** None needed — headers match canonical schema exactly. The ingestion
  module still supports case/space/dash variations and aliases (see `COLUMN_ALIASES` in `app/data/models.py`).
- **Data types (after ingestion):**
  - `ticket_id`, `agent_id`, `issue_summary`, `category`, `priority`, `status`: string
  - `created_at`: datetime (`datetime64[ns]`, stored as ISO text `YYYY-MM-DD HH:MM:SS` in SQLite)
  - `response_time_hrs`, `resolution_time_hrs`, `customer_rating`: float with nullable values
- **Date range:** 2024-01-01 08:54:00 → 2024-03-30 18:06:00.
- **Missing values:** `resolution_time_hrs` = 173, `customer_rating` = 173; all other columns 0.
  The 173 nulls correspond exactly to the 173 unresolved tickets (Open 111 + Escalated 62).
  Resolved tickets (327) all have both resolution time and rating. No unresolved ticket has a resolution
  time or rating; no resolved ticket is missing either.
- **Duplicate ticket IDs:** 0 (500 unique: `TKT-001` … `TKT-500`).
- **Categorical values:**
  - category: General 189, Billing 159, Technical 152
  - priority: Medium 169, Low 142, High 134, Critical 55
  - status: Resolved 327, Open 111, Escalated 62
  - customer_rating: 1.0 (14), 2.0 (33), 3.0 (69), 4.0 (116), 5.0 (95), null 173
  - agent_id: AGT-01 … AGT-12 (12 agents)
  - issue_summary: 26 distinct summaries
  - created_at: 495 distinct timestamps (5 duplicate timestamps are different tickets, not duplicate IDs)
- **Ranges:** resolution_time_hrs min 1.2, max 119.7, mean 19.16 (327 resolved); response_time_hrs min 0.2,
  max 5.0, mean 2.62. No negative values.
- **Data quality issues:** None blocking. All values valid; the workbook is clean. Only expected nulls on
  unresolved tickets. One dataset limitation: **no `resolved_at` timestamp**, so "resolved in period" is
  approximated by `created_at` and documented.
- **Ingestion summary (actual):** total_rows_read 500, valid 500, invalid 0, duplicates 0,
  successful_insertions 500, SQLite table `tickets` has 500 rows.

---

## 3. Architecture

- **Stack:** Python 3.11.6, FastAPI 0.111.0, Pydantic v2, Pandas, openpyxl, SQLite (`sqlite3`), Streamlit 1.56.0,
  requests, httpx (TestClient), pytest, python-dotenv, Python logging. LLM: Ollama (local, free) default model
  `qwen2.5:3b` (configurable via `OLLAMA_MODEL`). No paid APIs, no LangChain/RAG/vector DB.
  Optional Docker support added on 2026-12-16 (Dockerfile, docker-compose.yml, .dockerignore):
  `docker compose up --build` runs ollama + one-time model pull + backend + frontend.

- **Diagram (simplified; Mermaid version in README.md):**
  ```
  User -> Streamlit (frontend/dashboard.py) --HTTP--> FastAPI (app/api/routes.py)
                                                          |
     +----------------------+----------------------------+------------------------+
     v                      v                            v                        v
  Query Service        Analytics Engine             Anomaly Detection        Ticket Explorer
  -> LLM Parser        (app/analytics/metrics.py)   (app/analytics/anomalies) (SQLite via /tickets)
  -> Pydantic
  -> Query Executor (Pandas)
     |
     v
  SQLite (data/support_tickets.db) <--- Excel ingestion (app/data/ingestion.py) <--- AI_Intern_support_tickets.xlsx
  ```

- **Data flow:**
  1. `POST /ingest` or startup (`ensure_ingested`) calls `ingest_workbook()`.
  2. Workbook located (`locate_workbook`), sheet selected by required columns (`select_sheet`), read with
     `pandas.read_excel(..., engine="openpyxl")`.
  3. `validate_rows()` normalizes headers/values, converts types, validates categories/priority/status/rating,
     rejects duplicates (first occurrence kept), returns valid rows + rejected rows with reasons.
  4. `database.replace_tickets()` atomically replaces the `tickets` table; summary saved in `ingestion_meta`.
     Unchanged workbook hash -> skip unless `force=True`.
  5. Analytics/anomaly/query endpoints read the full ticket table into a Pandas DataFrame.

- **Component responsibilities:**
  - `app/config.py`: env-driven settings, reference time, anomaly thresholds.
  - `app/data/models.py`: canonical columns, aliases, allowlists for query fields/operators/metrics.
  - `app/data/ingestion.py`: workbook discovery, sheet selection, validation, summary, safe re-ingestion.
  - `app/data/database.py`: SQLite schema, atomic replace, DataFrame load, metadata, health check.
  - `app/analytics/metrics.py`: all analytical functions with strict null handling.
  - `app/analytics/anomalies.py`: three detectors, severity rules, filtering, thresholds info.
  - `app/core/llm.py`: `OllamaClient` (`check_availability`, `generate_json`), JSON extraction, errors.
  - `app/core/query_parser.py`: `QueryIntent`, `QueryFilter`, `MetricFilter` Pydantic schemas, prompt builder,
    `parse_question` with one retry.
  - `app/core/query_executor.py`: date presets, filter application, metric computation, sorting/limits,
    grouped aggregation with `having`, deterministic `format_answer`.
  - `app/services/query_service.py`: orchestrates question → intent → execution → response; maps errors to
    503/422/502.
  - `app/api/routes.py` + `app/api/schemas.py`: REST endpoints and response models.
  - `app/main.py`: FastAPI app, CORS, lifespan init + startup ingestion, logging.
  - `frontend/dashboard.py`: Streamlit pages consuming only the API via `requests.Session` (trust_env False to
    avoid system proxies for localhost).
  - `run.py`: cross-platform launcher (uvicorn + streamlit subprocesses, readiness poll on `/`, Ctrl+C/SIGBREAK
    cleanup, port checks).

- **LLM flow:** question → structured prompt (schema, allowlists, semantics, examples, reference time, dataset
  date range) → Ollama `/api/chat` with `format: "json"`, temperature 0 → parsed JSON → `QueryIntent`
  validation (allowlists for fields/operators/metrics/group_by/limit, `having` requires group_by+aggregate) →
  deterministic post-processing guardrails (`_post_process_intent`) → on validation failure, one retry with
  the error message → still invalid → `QueryParseError` → API 422. Ollama unreachable/model missing →
  `LLMUnavailableError` → API 503. LLM never computes results or writes SQL.
  - Guardrail 1: an explicit time phrase in the question (this/last month/week, today, yesterday, latest
    month/week, last 7/30 days) is injected as a `created_at` `date_range` filter if the model omitted it.
  - Guardrail 2: a raw column in `metric` on a `list`/`count` intent is folded into `sort_by`/ignored.
  - Guardrail 3: `having` is dropped if the question contains no number and no threshold wording
    (fixes "most/highest" being misread as `having eq 1`).

- **Analytics flow:** DataFrame from SQLite → functions in `metrics.py`; nulls skipped, resolution metrics use
  only Resolved tickets with non-null resolution time, ratings use only non-null ratings.

- **Anomaly flow:** `detect_anomalies(df, as_of, severity, anomaly_type)` runs three detectors and returns
  `total_anomalies`, `filtered_count`, `by_severity` (keys always present), `by_type` (keys always present),
  `anomalies` (filtered list), `thresholds` (method + stats).

---

## 4. Implementation Status

Legend: `[x]` completed and verified; `[~]` in progress; `[ ]` not started; `[!]` blocked.

- [x] Inspect workspace and actual Excel workbook (sheet `in`, 500 rows, schema verified)
- [x] Excel ingestion with validation, duplicate detection, null preservation, summary
- [x] SQLite storage with schema, indexes, atomic replace, hash-based skip, force re-ingest
- [x] Analytics engine (all required metrics, null-safe, cross-checked against direct Pandas)
- [x] Date filtering: today, yesterday, this_week, last_week, this_month, last_month, last_7_days,
      last_30_days, latest_week, latest_month, explicit between/eq; empty historical periods explained
- [x] Anomaly 1: IQR long resolution time (resolved tickets only)
- [x] Anomaly 2: unresolved High/Critical tickets older than 24h, configurable `as_of`
- [x] Anomaly 3: IQR long response time (0 flagged on this dataset; max 5.0h < threshold 7.65h)
- [x] Anomaly output with ticket_id, type, severity, description, metric value, threshold, recommendation + counts
- [x] Natural language query schema (Pydantic) with allowlists, alias normalization, `having` clause,
      one controlled retry, deterministic guardrails, graceful 422/503 errors
- [x] Query executor (count/list/aggregate/grouped/top-N/bottom-N/date filters) — pure Pandas, no SQL/code exec
- [x] Live Ollama integration verified with real Ollama v0.40.22 + `qwen2.5:3b`: all 15 assessment sample
      questions ran through the real pipeline (Ollama → validation → executor) and produced correct answers;
      live HTTP `POST /query` verified (HTTP 200, ~3–4s warm, 5.9s cold restart). Earlier, `/query` with
      Ollama stopped was verified to return 503 `llm_unavailable` and `/health` reported the LLM unavailable.
      Four small-model slips found in the first real run were fixed (see §6 and §9): dropped `this month`
      filter, raw column in `metric` for a list question, `count` instead of `list` for "show tickets",
      and `having: eq 1` used for "most".
- [x] FastAPI endpoints: `/health`, `/query`, `/anomalies`, `/tickets`, `/analytics/summary`, `/ingest`, `/docs`
- [x] Streamlit dashboard pages implemented and connected to API; server verified HTTP 200 / `_stcore/health` ok.
      All four pages checked in a real Chrome browser (Playwright) with live Ollama on 2026-12-16: no
      Streamlit exceptions or console errors; AI Assistant answered live questions; Anomaly filters and
      Inspect selector, Ticket Explorer search/pagination/ticket lookup worked (see §9 and §10).
- [x] `python run.py` single-command startup verified (backend 200, Streamlit 200, docs 200; graceful shutdown
      tested via SIGBREAK: exit code 0, child stopped, port freed)
- [x] Automated tests: 81 passed (mocked LLM; no running Ollama required)
- [x] README.md with real verified numeric examples
- [x] PROJECT_CONTEXT.md (this file)
- [x] docs/ARCHITECTURE.md and docs/DECISIONS.md
- [x] Docker Compose startup (`docker compose up --build`) verified on 2026-12-16: ollama healthy,
      `ollama-pull` downloaded `qwen2.5:3b` and exited 0, backend healthy with 500 tickets, frontend 200,
      live `POST /query` answered "Which agent has the lowest average customer rating?" → AGT-08 3.48
      (first query 44s cold in container, CPU-only)
- [x] requirements.txt, .env.example, .gitignore
- [x] Git repository initialized and pushed to https://github.com/Shirshak-dugtal/ai-system
- [ ] P2 optional: query history, exports, extra charts (intentionally not started)

---

## 5. Files Created or Modified

All files were created from scratch in the existing project directory (no nested project folder).

| File | Purpose | Important functions / contents | Dependencies | Status |
|---|---|---|---|---|
| `AI_Intern_support_tickets.xlsx` | Provided assessment dataset | Never modified; verified unchanged by test | — | untouched |
| `app/__init__.py`, `app/*/__init__.py`, `tests/__init__.py` | Package markers | — | — | done |
| `app/config.py` | Env config | `Settings` (LLM default timeout 120s), `settings`, `reset_settings()`, `get_reference_time()` | python-dotenv | done |
| `app/data/models.py` | Schema and allowlists | `CANONICAL_COLUMNS`, `COLUMN_ALIASES`, `ALLOWED_*`, `METRIC_TO_FIELD`, `DATE_PRESETS`, `TicketRecord`, `RejectedRow` | stdlib | done |
| `app/data/database.py` | SQLite operations | `init_db`, `get_connection`, `count_tickets`, `replace_tickets`, `load_tickets_df`, `set_meta`, `get_meta`, `check_database`, `_db_path` | sqlite3, pandas | done |
| `app/data/ingestion.py` | Excel ingestion | `IngestionError`, `normalize_columns`, `locate_workbook`, `select_sheet`, `read_workbook`, `validate_rows`, `ingest_workbook`, `get_ingestion_status`, `ensure_ingested` | pandas, openpyxl, database, models | done |
| `app/analytics/metrics.py` | Analytics functions | `total_tickets`, `open_tickets`, `resolved_tickets`, `escalated_tickets`, `critical_tickets`, `unresolved_tickets`, `average_response_time`, `average_resolution_time`, `average_customer_rating`, `tickets_by_*`, `agent_performance`, `lowest_rated_agents`, `highest_rated_agents`, `top_performing_agents`, `resolution_time_by_category`, `monthly_distribution`, `summary_metrics`, `full_analytics` | pandas | done |
| `app/analytics/anomalies.py` | Anomaly detection | `detect_resolution_time_anomalies`, `detect_unresolved_high_priority_anomalies`, `detect_response_time_anomalies`, `detect_anomalies` | pandas, config | done |
| `app/core/llm.py` | Ollama client | `LLMError`, `LLMUnavailableError`, `LLMResponseError`, `extract_json`, `OllamaClient.check_availability`, `OllamaClient.generate_json`, `get_llm_client`, `check_llm_availability` | requests, config | done |
| `app/core/query_parser.py` | LLM prompt + schema validation | `QueryFilter`, `MetricFilter`, `QueryIntent`, `build_system_prompt`, `parse_question` (retry once), alias maps, `infer_date_presets`, `_post_process_intent` guardrails | pydantic, llm, models | done |
| `app/core/query_executor.py` | Deterministic execution | `resolve_date_preset`, `apply_filters`, `compute_metric`, `execute_intent`, `format_answer`, `describe_filter` | pandas, parser schema | done |
| `app/services/query_service.py` | Query orchestration | `QueryServiceError`, `answer_question` | parser, executor, database | done |
| `app/api/schemas.py` | API models | `QueryRequest`, `QueryResponse`, `TicketRecord`, `TicketListResponse`, `AnomalyItem`, `AnomalyResponse`, `IngestRequest`, `IngestResponse`, `AnalyticsSummaryResponse`, `HealthResponse` | pydantic | done |
| `app/api/routes.py` | REST endpoints | `root`, `health`, `query`, `anomalies`, `tickets`, `analytics_summary`, `ingest` | fastapi, services, analytics, data | done |
| `app/main.py` | FastAPI app | `app`, `lifespan` (init DB + ensure ingested), CORS, logging | fastapi, routes, data | done |
| `frontend/dashboard.py` | Streamlit UI | Overview, AI Assistant, Anomaly Detection, Ticket Explorer; `api_get`, `api_post`, `show_api_error`, `load_health` | streamlit, pandas, requests | done |
| `run.py` | Single-command launcher | `port_in_use`, `wait_for_backend` (polls `/` via http.client, bypasses proxies), `terminate_process`, `main`; flags `--backend-only`, `--frontend-only`, `--api-port`, `--streamlit-port`; SIGBREAK handler | subprocess, http.client, app.config | done |
| `tests/conftest.py` | Test fixtures | `actual_workbook`, `isolated_db`, `ingested_db`, `build_fixture_workbook`, `fixture_rows` | pytest, pandas, openpyxl | done |
| `tests/test_ingestion.py` | Ingestion tests (10) | Actual workbook, types/nulls, missing file/columns, headers, duplicates/invalid rows, re-ingestion, file untouched | pytest | done |
| `tests/test_analytics.py` | Analytics tests (8) | Counts, averages/null handling, grouped, agent perf, actual-data cross-check, date filters | pytest | done |
| `tests/test_queries.py` | Query tests (39) | Schema allowlists/aliases, mocked LLM parsing/retry, executor correctness, having, date presets, service errors, date-phrase injection, unjustified-`having` guardrail | pytest | done |
| `tests/test_anomalies.py` | Anomaly tests (8) | IQR fixtures, age boundary/severity, configurable thresholds, real dataset counts, `as_of` | pytest | done |
| `tests/test_api.py` | API tests (16) | Health variants, query success/503/422, anomalies filters, tickets pagination/filters, analytics, ingest, no-data 503, OpenAPI | pytest, TestClient | done |
| `README.md` | Full project documentation | All 24 requested sections, verified numbers | — | done |
| `PROJECT_CONTEXT.md` | This handover file | Sections 1–13 | — | done |
| `docs/ARCHITECTURE.md`, `docs/DECISIONS.md` | Supporting docs | Component/data-flow details and decision rationale | — | done |
| `Dockerfile`, `.dockerignore` | Image for backend and frontend (Python 3.11-slim, installs requirements, copies app, frontend, workbook) | Default CMD runs uvicorn on 8000; frontend service overrides with streamlit on 8501 | — | done |
| `docker-compose.yml` | Full stack | Services: `ollama` (image `ollama/ollama:latest`, named volume `ollama_models`), `ollama-pull` (one-time `ollama pull qwen2.5:3b`), `backend` (8000, `./data` bind mount, waits for pull), `frontend` (8501, `API_BASE_URL=http://backend:8000`, waits for backend healthcheck) | Docker Compose | done |
| `requirements.txt` | Dependencies | fastapi, uvicorn[standard], pydantic, pandas, openpyxl, streamlit, requests, httpx, pytest, python-dotenv | — | done |
| `.env.example`, `.gitignore` | Config template / ignores | Env vars documented; ignores `.env`, `data/`, caches | — | done |

Generated at runtime (gitignored): `data/support_tickets.db`.
Local verification tooling (gitignored, not part of submission): `.tools/ollama/` (portable Ollama v0.40.22
Windows binary) and `.tools/ollama-models/` (`qwen2.5:3b`, 1.93 GB), plus `.tools/live_llm_results.json`
(saved output of the final real-LLM question run).

---

## 6. Technical Decisions

- **Why FastAPI:** Simple typed Python API with automatic Swagger (`/docs`), Pydantic validation built in,
  easy `TestClient` testing, no paid services.
- **Why Streamlit:** Fastest way to deliver an understandable dashboard in an intern timeframe; talks to the
  API only (separation of concerns preserved).
- **Why SQLite:** Zero-config local relational store, fits 500 rows, easy safe re-ingestion with a transaction;
  Pandas loads it directly for analytics.
- **Why Ollama:** Free, local, no API keys, JSON/structured output support. Provider isolated behind
  `OllamaClient` interface (`generate_json`, `check_availability`) so another provider can be added later.
- **How LLM query interpretation works:** The LLM receives strict schema/allowlists/reference date/dataset
  range/examples and returns JSON only. `QueryIntent` Pydantic validation checks every field against
  allowlists (`ALLOWED_FIELDS`, `ALLOWED_OPERATORS`, `ALLOWED_METRICS`, `ALLOWED_GROUP_FIELDS`), forbids extra
  keys, constrains `limit` 1–1000, validates date presets. Alias normalization maps friendly operation/operator
  variants (`filter` → list, `average`+`customer_rating` → `average_customer_rating`, `top_n` → aggregate with
  descending sort). On invalid output, one retry is made with the validation error included.
- **How Python executes analytics:** `execute_intent` applies validated filters in Pandas, computes
  allowlisted metrics (`mean`/`sum`/`min`/`max`/count), groups by allowlisted categorical field, applies
  optional `having` metric filter, sorts, limits, and `format_answer` builds the response text strictly from
  computed results. The LLM never supplies numbers. No SQL or Python from the LLM is executed.
- **How anomalies are detected:** Three explainable statistical rules (see README section 21 and
  `app/analytics/anomalies.py`). Resolution IQR on resolved tickets only (`Q3 + 1.5*IQR`, high if above
  `Q3 + 3*IQR`); unresolved High/Critical age > 24h vs reference time (default now, `as_of` override);
  response IQR on all tickets. Thresholds configurable via env vars and returned in API responses.
- **Date reference:** relative presets (`this_month`, `today`, …) use system date (`datetime.now()`) unless
  `REFERENCE_TIME` is set. `latest_week`/`latest_month` use the dataset's latest `created_at`. Since the
  dataset is 2024, current-period questions return 0 with an explanatory note.
- **Null policy:** unresolved tickets are never treated as zero resolution time or zero rating; averages skip
  nulls; resolution-time metrics additionally restrict to `status == "Resolved"`.
- **Ingestion strategy:** Locate workbook (`SUPPORT_EXCEL_PATH` or root scan), pick sheet with required
  columns, validate rows, atomically replace `tickets` table, store summary + file SHA-256 in
  `ingestion_meta`. Unchanged hash + non-empty DB → skip (unless `force=True`). Invalid rows are never
  silently dropped — recorded in `rejected_rows` with Excel row index, ticket_id and reasons.
- **Launcher readiness:** `run.py` polls `/` with `http.client` (direct connection, ignores system proxy)
  rather than `/health`, because `/health` also probes Ollama and can take ~4s when Ollama is unavailable.
  The dashboard and Ollama client use `requests.Session` with `trust_env = False` for the same reason.
- **`having` clause:** Added because "Show agents with average customer ratings below 3" filters on an
  aggregated metric, not on raw rows. It only applies to `aggregate` + `group_by`.
- **LLM robustness guardrails (added after real-model testing):** The first real `qwen2.5:3b` run exposed
  small-model slips: omitted the `created_at` filter for "this month"; put `resolution_time_hrs` in `metric`
  for a list question; chose `count` for a "show tickets" question; emitted `having: {eq: 1}` for "handled
  the most tickets". Fixes: (a) stronger prompt rules + two extra few-shot examples; (b) `_post_process_intent`
  deterministically injects a date preset when an explicit time phrase is present and the model omitted the
  filter (preserving any date filter the model did add); (c) folds raw-column `metric` on list/count into
  `sort_by`/ignores it; (d) drops `having` when the question has no digit and no threshold word. After these
  fixes the real-model run answered all 15 questions correctly.
- **LLM timeout default 120s:** the first ever request on the build machine timed out at 60s while Ollama
  loaded the model/initialized the GPU; later cold restarts took ~6s and warm requests ~3–4s. Default raised
  to 120s to leave margin for slower machines.

---

## 7. Environment Configuration

All variables optional; defaults in parentheses. Copy `.env.example` → `.env`. **No real secrets exist.**

| Variable | Default | Explanation |
|---|---|---|
| `SUPPORT_EXCEL_PATH` | `AI_Intern_support_tickets.xlsx` | Path to the assessment workbook |
| `DB_PATH` | `data/support_tickets.db` | SQLite database file |
| `LLM_PROVIDER` | `ollama` | LLM provider (only `ollama` supported currently) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API base URL |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Model used for query interpretation (check with `ollama list`) |
| `LLM_TIMEOUT_SECONDS` | `120` | Timeout for Ollama calls (generous for first-request model load) |
| `API_HOST` | `127.0.0.1` | Backend bind host |
| `API_PORT` | `8000` | Backend port |
| `STREAMLIT_PORT` | `8501` | Dashboard port |
| `API_BASE_URL` | `http://127.0.0.1:8000` | API URL used by the Streamlit dashboard (set by `run.py`) |
| `REFERENCE_TIME` | unset | Optional fixed ISO datetime for relative date queries; unset = system time |
| `ANOMALY_IQR_MULTIPLIER` | `1.5` | IQR multiplier for resolution/response outlier threshold |
| `ANOMALY_IQR_EXTREME_MULTIPLIER` | `3.0` | IQR multiplier for `high` severity |
| `ANOMALY_UNRESOLVED_AGE_HRS` | `24` | Age threshold for unresolved High/Critical tickets |

---

## 8. Execution Commands

```bash
# Install dependencies (Python 3.11)
pip install -r requirements.txt

# Optional: create venv first
python -m venv .venv && source .venv/Scripts/activate      # Windows Git Bash
# python -m venv .venv && source .venv/bin/activate        # Linux/macOS

# Start / install Ollama (standard install: https://ollama.com/download, or winget/brew)
ollama --version
ollama serve                                               # if the service is not already running

# Download a model and verify
ollama pull qwen2.5:3b
ollama list
curl http://localhost:11434/api/tags

# Portable copy used for verification in this workspace (under the gitignored .tools/ folder):
#   OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MODELS="D:/ai intern/.tools/ollama-models" ./.tools/ollama/ollama.exe serve
#   OLLAMA_HOST=127.0.0.1:11434 ./.tools/ollama/ollama.exe pull qwen2.5:3b

# Start the whole project (backend + frontend)
python run.py

# Run the API separately
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Run Streamlit separately (backend must already be running)
API_BASE_URL=http://127.0.0.1:8000 python -m streamlit run frontend/dashboard.py --server.port 8501

# Run tests (no Ollama needed; LLM mocked)
python -m pytest -q

# Re-ingest the workbook manually against a running backend
curl -X POST http://127.0.0.1:8000/ingest -H "Content-Type: application/json" -d "{\"force\": true}"

# Or delete/ignore DB (app re-ingests automatically on next startup):
rm -f data/support_tickets.db
```

---

## 9. Testing History

Last full run: **2026-12-16**, command `python -m pytest -q`, result **81 passed in 4.82s** (re-run after the
anomaly `as_of` formatting tweak and dashboard/browser pass; still 81 tests, none skipped). Earlier runs:
81 passed on 2026-12-15 after the real-LLM guardrail fixes (`81 passed in 6.73s`); before that 76, then 78
after `having` tests, then 81 after 3 guardrail tests were added.

| Test name / group | What it checks | Actual result | Pass/Fail | Last run |
|---|---|---|---|---|
| `tests/test_ingestion.py` (10 tests) | Actual workbook sheet/rows/types/nulls/date range, missing workbook/columns, header normalization, multi-sheet selection, fixture duplicate & invalid-row rejection with reasons, re-ingestion skip/force/change, original workbook unchanged | 10 passed | Pass | 2026-12-15 |
| `tests/test_analytics.py` (8 tests) | Counts, null-aware averages, grouped counts, agent perf, lowest/highest rated agents, resolution by category, monthly distribution, cross-check vs direct Pandas on real data, relative/explicit/latest date filters | 8 passed | Pass | 2026-12-15 |
| `tests/test_queries.py` (39 tests, incl. parametrized schema rejections) | Allowlist rejection of bad fields/operators/metrics/limits/extra keys, alias normalization, mocked LLM parsing, one retry on invalid JSON, 503/422 service errors, executor matches Pandas, grouped lowest-rated agent, resolution-only-resolved rule, list sort/limit/truncation, in/contains/is_null filters, relative `this_month` empty + note, `latest_month` = 188, `having` and its validation, end-to-end service with fake LLM, date-phrase inference/injection without duplication, raw-column `metric` normalization, unjustified `having` dropped while threshold `having` kept | 39 passed | Pass | 2026-12-15 |
| `tests/test_anomalies.py` (8 tests) | IQR thresholds on controlled fixture (Q1 7, Q3 11, upper 17, extreme 23), unresolved tickets excluded from IQR, age rules/severity incl. exact 24h boundary, response IQR outlier, output shape/filters, configurable thresholds, real dataset counts (101 total / 21 long-resolution / 80 unresolved / 0 response), `as_of` early date gives 0 unresolved flags | 8 passed | Pass | 2026-12-15 |
| `tests/test_api.py` (16 tests) | `/health` ready/down/no-data, `/query` 200 with 31 count + 503 `llm_unavailable` + 422 `invalid_llm_output` + 422 empty, `/anomalies` counts + severity/type filters + `as_of`, `/tickets` pagination (500 total, 50 pages at 10), filters/search/sort/null fields/invalid params, `/analytics/summary` values, `/ingest` skip/force, no-data 503 for analytics/anomalies, OpenAPI paths + `/docs` 200 | 16 passed | Pass | 2026-12-15 |
| Real LLM integration — run 1 (manual, real Ollama 0.40.22 + qwen2.5:3b) | All 15 assessment questions through `answer_question()` with a real model | 13/15 initially correct; found: (1) first request timed out at 60s (cold load) → timeout default raised to 120s; (2) Q3 dropped `this month` filter; (3) Q14 put `resolution_time_hrs` in `metric` and failed validation; (4) Q13 chose `count` instead of `list` for "Show…"; Q12 later showed `having: eq 1` for "most" | Issues identified and fixed | 2026-12-15 |
| Real LLM integration — run 2 (manual, after prompt+normalization fixes) | All 15 questions again with real model | 15/15 answered; remaining semantic slips: Q3 still dropped `this month`; Q12 emitted `having: {eq: 1}` for "handled the most tickets" | 15 answered, 2 semantic slips | 2026-12-15 |
| Real LLM integration — final run (manual, after deterministic guardrails) | All 15 questions again with real model | **15/15 answered correctly**: open 111; critical unresolved 31; this-month → 0 with explanation (correct: dataset 2024 vs reference Dec 2026); lowest rating AGT-08 3.48; Technical rating 3.74; Critical >12h list 3 tickets (TKT-238 53.4h, TKT-255 66.6h, TKT-446 60.6h); Billing resolution 16.33h (101); General 189; escalated 62; agents <3 rating → none; avg response 2.62h; most tickets AGT-09 50; unresolved High list 49; top-5 slowest 108/369/130/466/409; category resolution Technical 20.59/General 20.28/Billing 16.33. Warm times ~3.2–4.2s per request | Pass | 2026-12-15 |
| Live HTTP `/query` with real Ollama (running app) | `/health` shows `natural_language_query_available: true`; 8 live `POST /query` calls incl. previously failing questions and `latest month` variant (AGT-01, 16) | All HTTP 200 with correct answers; `latest_month` → AGT-01 16 (2024-03); `this_month` → explained empty; top-5 slowest and 49-row High list correct | Pass | 2026-12-15 |
| Cold-start check (restarted Ollama, first request with default 120s timeout) | First `POST /query` after killing/restarting Ollama server | HTTP 200 in 5.9s, answer "There are 111 tickets matching status = Open." | Pass | 2026-12-15 |
| Docker Compose live check (2026-12-16, Docker 29.7.2, Compose v5.4.0) | `docker compose up -d --build` from clean images; then host checks on `/`, `/health`, `/analytics` data, live `POST /query`, Streamlit `/_stcore/health` and `/`, container-to-container `http://backend:8000/health` from the frontend container | All 4 containers started (ollama healthy, ollama-pull completed, backend healthy, frontend running); `/health` → ok, 500 tickets, `nl=True`, model `qwen2.5:3b`; `/query` → "AGT-08 lowest average rating 3.48" in 44s (cold CPU); frontend returned 200 and reached the backend; DB written to `./data/support_tickets.db`. First build downloads images + ~2 GB model | Pass | 2026-12-16 |
| Browser pass — Streamlit dashboard with live Ollama (Playwright + installed Chrome, 1500px viewport, headless) | All four pages: Overview metrics/charts/tables; AI Assistant asked "Which agent has the lowest average customer rating?" and "What are the top five slowest resolved tickets?" with real `qwen2.5:3b`; Anomaly Detection initial counts, severity=high (91), high + long_resolution_time (11), reset filters, Inspect selector (default TKT-108 and selected TKT-369 full reason/metric/recommendation); Ticket Explorer initial 500 rows / page 1 of 25, search "invoice" → 32 matches (2 pages), Next/Previous pagination, ticket lookup TKT-001 details; checked for `stException` blocks and browser console/page errors | 0 exceptions and 0 console errors on all pages; AI Assistant answer AGT-08 3.48 arrived in ~9–11s (cold model), list question returned top-5 note and table; all filters/pagination/lookup passed. UI fixes made after first pass: stacked Overview agent tables and dropped `rated_tickets` from its display table; shortened anomaly chart labels; removed microseconds from `reference_time`; added compact anomaly table + Inspect panel; replaced deprecated `use_container_width=True` with `width="stretch"` (Streamlit 1.56) | Pass | 2026-12-16 |
| Live app smoke test | `python run.py` starts backend + Streamlit; `/`, `/docs`, `/_stcore/health` respond 200; `/analytics/summary`, `/anomalies`, `/tickets`, `/ingest` return real data; `/query` returns 503 without Ollama; graceful shutdown via SIGBREAK exits 0, stops child, frees port | Backend 200, Streamlit 200, docs 200, `_stcore/health` = ok, shutdown exit 0; `/query` HTTP 503 `llm_unavailable` when Ollama stopped, HTTP 200 when running | Pass | 2026-12-15 |
| Query engine example run (scripted intents) | 16 sample questions through `answer_question` with scripted LLM intents on real DB | All produced answers matching dataset (e.g., open 111, critical unresolved 31, lowest rating AGT-08 3.48, avg Billing resolution 16.33h, escalated 62, avg response 2.62h, top agent AGT-09 50, unresolved High 49, top-5 slowest 108/369/130/466/409, Technical resolution 20.59h) | Pass | 2026-12-15 |

Never report unexecuted tests as executed. All real-LLM manual tests listed above were actually executed on
2026-12-15 with Ollama v0.40.22 and `qwen2.5:3b`; the browser pass was executed on 2026-12-16 with the same
model and installed Chrome via Playwright (headless).

---

## 10. Known Issues

- **Ollama not on system PATH:** no standard Ollama install exists on this machine. For verification a
  project-local portable copy was extracted to `.tools/ollama/` with models in `.tools/ollama-models/`.
  It is NOT running now (all background processes stopped) and `.tools/` is gitignored, so it won't be in the
  submission. To run live queries on this machine, either install Ollama normally + `ollama pull qwen2.5:3b`,
  or start the portable server:
  `OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MODELS="D:/ai intern/.tools/ollama-models" ./.tools/ollama/ollama.exe serve`.
- **Small-model reliability (verified only with qwen2.5:3b):** the model occasionally slips on phrasing
  (dropped `this month`, chose `count` for "show tickets", put a raw column in `metric`, emitted
  `having: eq 1` for "most"). Prompt rules + deterministic guardrails in `app/core/query_parser.py` now
  handle these; retry-once + 422 covers remaining invalid JSON. Other models/phrasings may still need prompt
  tuning. Do not replace this with hardcoded answers.
- **Cold-start latency:** first-ever request took >60s while Ollama loaded the model/initialized the GPU
  (default `LLM_TIMEOUT_SECONDS` now 120); after an Ollama restart the first request took 5.9s; warm requests
  take ~3–4s on this machine's GPU. On CPU-only machines responses will be slower; raise `LLM_TIMEOUT_SECONDS`
  if needed.
- **`/health` latency without Ollama:** the Ollama availability probe can take ~3–4s when connections to
  `localhost:11434` hang. The launcher polls `/` (fast) instead; the dashboard health call may take a few
  seconds when Ollama is stopped. Fine when Ollama is running.
- **Redundant filter wording:** for "How many tickets are escalated?" the model sometimes emits both
  `status != Resolved` and `status = Escalated`; the result is still correct (62) and the answer text lists
  both filters harmlessly.
- **"This month"/relative queries on historical data return 0** by design; answer includes a note explaining
  reference window vs dataset range and suggests `latest_month`/`latest_week`. Use `REFERENCE_TIME` to test
  relative dates against 2024.
- **No `resolved_at`:** period queries for resolution are approximations by `created_at` (documented).
- **Ambiguous "not resolved within 12 hours":** mapped to `resolution_time_hrs > 12` (excludes unresolved null
  resolution times). If needed later, add OR/boolean filter support.
- **Tie-breaking:** grouped results tie-break by group name alphabetically (AGT-08 vs AGT-11 both 3.48; AGT-08
  shown first).
- **Streamlit UI:** all four pages were checked in Chrome (Playwright, 1500px viewport, live Ollama) with
  0 exceptions and 0 console errors; narrower viewports were not tested in a browser, and wide tables
  scroll horizontally on small screens.
- **Anomaly detail table:** reasons are shortened in the table, and the Recommendation column shows a
  truncated summary (with "…"); the full reason, metric, threshold and recommendation for a selected
  ticket are shown in the "Inspect an Anomaly" panel below the table.
- **`/anomalies` `reference_time` format:** `thresholds.unresolved_high_priority.as_of` now omits
  microseconds (`YYYY-MM-DD HH:MM:SS`) for readability; the API still accepts ISO datetimes with or
  without fractional seconds for `as_of`.
- **Windows console encoding:** the em dash "—" in note strings may display as a replacement character in
  cp1252 terminals; harmless in API JSON/Streamlit.
- **No auth/rate limiting:** assessment scope only; not intended for public deployment.

---

## 11. Pending Tasks

**P0 — Critical**
- [x] Real Ollama verification: all 15 assessment questions answered correctly with `qwen2.5:3b`; prompt +
      guardrails fixed the issues found; live HTTP `/query` verified. **No open P0 items.**

**P1 — Important**
- [x] Browser click-through of all four Streamlit pages with the live LLM running (Playwright + Chrome,
      real Ollama on 2026-12-16; all pages passed with 0 exceptions/console errors; layout issues fixed).
- [x] `GET /health` shows `natural_language_query_available: true` when Ollama + model are running (verified).

**P2 — Optional**
- [ ] Query history in UI.
- [ ] Export answers/anomalies to CSV/Excel.
- [ ] Additional charts / advanced anomaly detection.
- [ ] Boolean OR filter support for compound conditions.

---

## 12. Exact Next Steps

1. Start Ollama (standard install, or the portable `.tools/ollama/ollama.exe serve` command with
   `OLLAMA_HOST`/`OLLAMA_MODELS` from §8) and confirm `curl http://localhost:11434/api/tags` lists `qwen2.5:3b`.
2. Start the app: `python run.py`; open http://127.0.0.1:8501 and http://127.0.0.1:8000/docs.
3. Confirm `GET /health` → `natural_language_query_available: true`.
4. If you change `frontend/dashboard.py`, re-check all four pages in a browser with Ollama running
   (Overview, AI Assistant, Anomaly Detection, Ticket Explorer — see §9 for the checks already done).
5. Optional robustness: try additional phrasings/models; if a phrasing misinterprets, improve
   `build_system_prompt`/guardrails in `app/core/query_parser.py` — never add hardcoded answers. Keep
   `AGENTS.md`-style docs (`README.md`, this file) in sync.
6. Re-run `python -m pytest -q` after any changes (currently 81 passed) and update Section 9 of this file.
7. GitHub submission: done on 2026-12-16 — repository initialized, files committed and pushed to
   https://github.com/Shirshak-dugtal/ai-system (`.tools/` and `data/` are gitignored; no secrets).
8. Docker alternative: `docker compose up --build` (needs Docker; no local Python/Ollama). Stop with
   `docker compose down`; `docker compose down -v` also deletes the cached model volume.

---

## 13. Agent Handover Instructions

- **Already implemented:** Full Excel ingestion/validation/SQLite storage, analytics metrics, three anomaly
  detectors, LLM query schema/prompt/client (Ollama), deterministic guardrails, Pandas query executor with
  date presets/having, query service, all required FastAPI routes + Swagger, Streamlit dashboard (4 pages),
  `run.py` launcher, 81 automated tests (all passing), README, docs, this context file.
- **Already tested:** All 81 mocked-LLM unit/API tests; **real Ollama v0.40.22 + qwen2.5:3b run of all 15
  assessment questions (15/15 correct after fixes)**; live HTTP `/query` checks incl. previously failing
  questions and a cold-start check; live API smoke test with and without Ollama; actual workbook ingestion
  (500 valid rows); actual anomaly counts; actual analytics values; scripted-intent query answers;
  single-command startup and graceful shutdown; original workbook unchanged; **browser pass over all four
  Streamlit pages with live Ollama in Chrome (Playwright) on 2026-12-16**.
- **Docker:** `Dockerfile`, `.dockerignore`, `docker-compose.yml` added and verified on 2026-12-16;
  README §16 Option B documents it. Docker is optional; `python run.py` remains the local path.
- **Still incomplete:** Optional P2 items only. No known functional gaps in P0/P1 work, and the browser
  pass found no remaining blocking UI issues.
- **Read first:** `PROJECT_CONTEXT.md` (this file) → `README.md` → `app/core/query_parser.py` (schema/prompt/
  guardrails) → `app/core/query_executor.py` (execution/formatting) → `app/data/ingestion.py` →
  `app/api/routes.py`.
- **What the next agent must do:** Follow Section 12 (mostly submission; browser check only needed if the
  UI changes), and keep `README.md` and this file updated with any changes (especially test results and
  model behavior notes).
- **Do not change unnecessarily:**
  - Do not modify/overwrite `AI_Intern_support_tickets.xlsx` or replace it with synthetic data.
  - Do not make the LLM compute numbers or execute LLM-generated SQL/Python.
  - Do not treat unresolved tickets as zero resolution time/rating.
  - Do not introduce paid APIs, LangChain/RAG/vector DBs, or heavy architecture.
  - Keep frontend↔backend communication through HTTP endpoints only.
  - Keep tests LLM-independent (mock responses); do not claim mocked tests as real-LLM tests.
  - Keep verified numbers in docs in sync if logic/thresholds change.
