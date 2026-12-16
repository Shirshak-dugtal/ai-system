# AI Support Intelligence

AI-powered customer support ticket analytics built for the DOTMappers AI Intern assessment.

The application ingests the assessment Excel workbook into SQLite, exposes analytical REST endpoints, lets
users ask questions in plain English (a local LLM interprets the question, Python calculates the answer),
finds explainable anomalies, and presents everything in a Streamlit dashboard.

> **Verified status:** 81 automated tests pass. `python run.py` starts both the FastAPI backend and the
> Streamlit dashboard. `docker compose up --build` also starts Ollama, the backend and the dashboard with no
> local Python or Ollama install; it was checked here with a live `/query` answer, 500 ingested tickets and
> a healthy dashboard. See [One-Command Startup](#16-one-command-startup). The full natural-language pipeline was also verified end to end against a real local
> Ollama instance (v0.40.22) running `qwen2.5:3b`: all 15 assessment sample questions were interpreted and
> answered correctly over `POST /query` (warm responses ~3–4s each). All four Streamlit pages were also
> checked in a real Chrome browser (Playwright) with live Ollama: no page errors, filters, pagination,
> ticket lookup, anomaly inspection and two live AI Assistant questions worked. See
> [Testing](#22-testing-instructions) and [Known limitations](#23-known-limitations) for details.

---

## 1. Project Title

**AI Support Intelligence** — Natural language analytics and anomaly detection for customer support tickets.

## 2. Project Overview

Support teams sit on ticket exports but lack an easy way to ask operational questions such as
"how many critical tickets are unresolved?" or "which agent has the lowest average rating?".

This project:

1. Loads the provided Excel workbook (`AI_Intern_support_tickets.xlsx`) into SQLite with validation.
2. Computes analytics with Pandas (counts, averages, agent performance, monthly trends, …).
3. Uses a local Ollama LLM only to translate an English question into a strict JSON query intent.
4. Validates that intent with Pydantic against allowlists and executes it deterministically in Python.
5. Detects anomalies with transparent statistical rules (IQR and age thresholds).
6. Exposes everything through FastAPI (`/docs` Swagger UI) and a Streamlit dashboard.

The LLM never calculates numbers and never generates SQL or Python code.

## 3. Business Problem

Support managers need quick, trustworthy answers about ticket volume, SLA performance, agent quality and
risky tickets. Manual spreadsheet analysis is slow and error-prone, while a general chatbot can hallucinate
numbers. This system combines natural-language access with deterministic, auditable calculations so every
answer is backed by the actual dataset.

## 4. Features

- **Excel ingestion** — sheet auto-detection, header normalization, row validation, duplicate detection,
  null preservation, safe re-ingestion (hash-based skip + atomic replace), ingestion summary.
- **Natural language queries** — Ollama translates the question to JSON; Pydantic validates; Pandas executes;
  controlled retry once on invalid model output; deterministic guardrails for common small-model slips
  (dropped date phrases, raw columns placed in `metric`, unjustified `having`); clear errors when the LLM
  is unavailable.
- **Analytics engine** — total/open/resolved/escalated/critical tickets, averages, distributions by
  category/priority/status/agent, agent performance, lowest/highest rated agents, resolution time comparisons,
  monthly distribution.
- **Anomaly detection** — long resolution time (IQR), unresolved high-priority tickets (age threshold),
  long response time (IQR); severity, explanation, recommendation, configurable thresholds.
- **REST API** — `/health`, `/query`, `/anomalies`, `/tickets`, `/analytics/summary`, `/ingest`, Swagger at `/docs`.
- **Streamlit dashboard** — Overview, AI Assistant, Anomaly Detection and Ticket Explorer pages that talk
  to the API over HTTP only.
- **Single-command launcher** — `python run.py` starts both services, prints URLs, and shuts both down cleanly.

## 5. Actual Dataset Details

Inspected directly from the provided workbook (not assumed):

| Property | Finding |
|---|---|
| File | `AI_Intern_support_tickets.xlsx` (project root) |
| Worksheets | `['in']` — the only sheet, and the one containing ticket data |
| Rows | **500** data rows |
| Columns | `ticket_id`, `created_at`, `category`, `priority`, `status`, `response_time_hrs`, `resolution_time_hrs`, `agent_id`, `customer_rating`, `issue_summary` |
| Column mapping needed | None — headers already match the canonical schema |
| `ticket_id` | 500 unique values (`TKT-001` … `TKT-500`); 0 duplicates, 0 missing |
| Date range (`created_at`) | 2024-01-01 08:54:00 → 2024-03-30 18:06:00 |
| Categories | General 189, Billing 159, Technical 152 |
| Priorities | Medium 169, Low 142, High 134, Critical 55 |
| Statuses | Resolved 327, Open 111, Escalated 62 |
| Agents | 12 (`AGT-01` … `AGT-12`) |
| `resolution_time_hrs` | 173 nulls — exactly the 173 unresolved (Open/Escalated) tickets |
| `customer_rating` | 173 nulls — exactly the unresolved tickets; values 1–5 otherwise |
| Data quality | No invalid categories/priorities/statuses, no negative values, no unresolved ticket with a resolution time or rating, no resolved ticket with a null resolution time/rating |
| Ingested result | 500 valid, 0 invalid, 0 duplicates, 500 rows in SQLite |

Notes:
- Unresolved tickets keep `NULL` resolution time and rating — they are never treated as zero.
- The schema has `created_at` and `resolution_time_hrs`, but **no `resolved_at` timestamp**, so filtering
  "resolved in period X" can only approximate by `created_at` (documented in Known limitations).
- The workbook is never modified. `SUPPORT_EXCEL_PATH` can point at another `.xlsx`/`.xls` file; if the
  configured path is absent, the loader searches the project root for `support_tickets.*` or any `.xlsx`.

## 6. Architecture Overview

```
User
  |
  v
Streamlit Dashboard (frontend/dashboard.py)  --HTTP-->  FastAPI REST API (app/api)
                                                              |
             |--------------------------|---------------------|--------------------|
             v                          v                     v                    v
     LLM Query Parser            Analytics Engine     Anomaly Detection     Ticket Explorer
  (app/core/query_parser.py)   (app/analytics)      (app/analytics)       (SQLite via /tickets)
             |                          |                     |
             v                          v                     v
   Structured JSON intent        Pandas execution      Pandas execution
             |                          |                     |
             v                          |                     |
   Pydantic validation  -------------->  +---- SQLite <-------+
             |
             v
   Python query executor (app/core/query_executor.py)
             |
             v
   Formatted answer + result rows (app/core/query_executor.py)
```

### LLM flow
`question → LLM (Ollama, JSON mode) → QueryIntent JSON → Pydantic allowlist validation → Python executor → answer`

- The LLM receives a strict prompt containing allowed fields, operators, metrics, date presets and examples.
- Deterministic guardrails then post-process the validated intent: a date phrase explicitly present in the
  question (e.g. "this month") is injected if the model omitted it, a raw column placed in `metric` for a
  list/count is folded into `sort_by`/dropped, and an unjustified `having` clause (no numeric threshold in the
  question) is removed.
- If validation fails, the parser retries once with the validation error appended.
- If the retry still fails, the API returns `422 invalid_llm_output`. If Ollama is unreachable/model missing,
  the API returns `503 llm_unavailable`.
- No SQL or Python generated by the model is ever executed.

### Analytics flow
`SQLite → Pandas DataFrame → reusable metric functions → JSON summaries and breakdowns`.

### Anomaly flow
`SQLite → Pandas DataFrame → three rule-based detectors → anomaly list with metric, threshold, severity,
description, recommendation`.

## 7. Architecture Diagram (Mermaid)

```mermaid
flowchart TD
    U[User] --> S[Streamlit Dashboard]
    S -->|HTTP requests| A[FastAPI REST API]
    A --> Q[Query Service]
    Q --> P[LLM Query Parser]
    P -->|structured prompt| L[Ollama local LLM]
    L -->|JSON intent| P
    P --> V[Pydantic validation + allowlists]
    V --> X[Python Query Executor - Pandas]
    X --> D[(SQLite tickets DB)]
    A --> AN[Analytics Engine - Pandas]
    AN --> D
    A --> AD[Anomaly Detection Engine]
    AD --> D
    A --> T[/GET tickets - pagination and filters/]
    T --> D
    I[Excel Workbook .xlsx] -->|openpyxl ingestion + validation| D
    A -->|answer + data| S
```

## 8. Technology Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, FastAPI, Pydantic v2, Uvicorn |
| Data | Pandas, openpyxl (Excel engine), SQLite (`sqlite3`) |
| LLM | Ollama with a local instruction-following model (default `qwen2.5:3b`, configurable) |
| Frontend | Streamlit |
| HTTP clients | `requests` (frontend and Ollama client), `httpx` (used by FastAPI TestClient) |
| Testing | Pytest, FastAPI TestClient (LLM calls mocked) |
| Config | python-dotenv (`app/config.py`), Python logging |

| Containers (optional) | Dockerfile + `docker-compose.yml` (backend, frontend, Ollama) |

No paid APIs, no API keys, no LangChain/LangGraph/RAG/vector databases/Kubernetes.

## 9. Folder Structure

```
.
├── AI_Intern_support_tickets.xlsx   # assessment workbook (never modified)
├── app/
│   ├── main.py                      # FastAPI app + lifespan startup ingestion
│   ├── config.py                    # env settings, reference time, thresholds
│   ├── api/
│   │   ├── routes.py                # /health, /query, /anomalies, /tickets, /analytics/summary, /ingest
│   │   └── schemas.py               # Pydantic request/response models
│   ├── core/
│   │   ├── llm.py                   # Ollama client + availability check
│   │   ├── query_parser.py          # prompt, QueryIntent schema, validation, retry
│   │   └── query_executor.py        # filters, date presets, metric execution, answer formatting
│   ├── data/
│   │   ├── ingestion.py             # Excel import, validation, summary, safe re-ingestion
│   │   ├── database.py              # SQLite schema, queries, metadata
│   │   └── models.py                # canonical columns, allowlists, dataclasses
│   ├── analytics/
│   │   ├── metrics.py               # all analytical functions
│   │   └── anomalies.py             # IQR resolution/response and unresolved high-priority detectors
│   └── services/
│       └── query_service.py         # orchestrates question -> intent -> execution -> response
├── frontend/
│   └── dashboard.py                 # Streamlit UI (Overview, AI Assistant, Anomalies, Ticket Explorer)
├── tests/                           # pytest suite (81 tests, LLM mocked)
├── docs/
│   ├── ARCHITECTURE.md
│   └── DECISIONS.md
├── data/                            # local SQLite DB (generated, gitignored)
├── PROJECT_CONTEXT.md               # persistent project memory / handover notes
├── README.md
├── requirements.txt
├── Dockerfile                       # image for backend and frontend
├── docker-compose.yml               # ollama + model pull + backend + frontend
├── .dockerignore
├── .env.example
├── .gitignore
└── run.py                           # single-command launcher
```

## 10. Prerequisites

- Python 3.11 (tested on 3.11.6 on Windows; should work on Linux/macOS)
- `pip`
- Ollama (optional for analytics/anomalies; required for natural language questions)

## 11. Python Environment Setup

```bash
python -m venv .venv
# Windows (Git Bash / PowerShell):
source .venv/Scripts/activate
# macOS / Linux:
# source .venv/bin/activate
```

## 12. Dependency Installation

```bash
pip install -r requirements.txt
```

Key packages: `fastapi`, `uvicorn[standard]`, `pydantic`, `pandas`, `openpyxl`, `streamlit`, `requests`,
`httpx`, `pytest`, `python-dotenv`.

## 13. Ollama Installation

Ollama is a free local LLM runtime. Install it from <https://ollama.com/download> (Windows/macOS/Linux),
or via a package manager where available (`brew install ollama`, `winget install Ollama.Ollama`).

Verify it is running (the desktop app starts the service automatically; otherwise run `ollama serve`):

```bash
ollama --version
curl http://localhost:11434/api/tags
```

If Ollama is not running, the API still starts and reports
`"natural_language_query_available": false` in `/health`; `/query` returns HTTP 503.

## 14. Ollama Model Setup

Check installed models first:

```bash
ollama list
```

Download a small instruction-following model (default in this project is `qwen2.5:3b`, ~2 GB):

```bash
ollama pull qwen2.5:3b
```

To use a different installed model, set `OLLAMA_MODEL` in `.env` (for example `llama3.2:3b`).

Manual check of the real LLM integration (with Ollama running and the model pulled):

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How many critical tickets are unresolved?"}'
```

## 15. Environment Configuration

Copy `.env.example` to `.env` and adjust if needed. All variables are optional.

| Variable | Default | Purpose |
|---|---|---|
| `SUPPORT_EXCEL_PATH` | `AI_Intern_support_tickets.xlsx` | Path to the assessment workbook |
| `DB_PATH` | `data/support_tickets.db` | SQLite database file |
| `LLM_PROVIDER` | `ollama` | LLM provider (currently `ollama`) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API base URL |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Instruction-following model used for query interpretation |
| `LLM_TIMEOUT_SECONDS` | `120` | Timeout for LLM calls (generous for first-request model load) |
| `API_HOST` | `127.0.0.1` | Backend bind host |
| `API_PORT` | `8000` | Backend port |
| `STREAMLIT_PORT` | `8501` | Dashboard port |
| `API_BASE_URL` | `http://127.0.0.1:8000` | URL the dashboard uses to reach the API |
| `REFERENCE_TIME` | empty (system time) | Optional fixed ISO datetime for relative date queries (`this_month`, `today`, …) |
| `ANOMALY_IQR_MULTIPLIER` | `1.5` | IQR multiplier for outlier thresholds |
| `ANOMALY_IQR_EXTREME_MULTIPLIER` | `3.0` | Threshold above which an IQR outlier is `high` severity |
| `ANOMALY_UNRESOLVED_AGE_HRS` | `24` | Age threshold for unresolved High/Critical tickets |

No secrets or paid API keys are required. Do not commit a real `.env` file (it is gitignored).

## 16. One-Command Startup

### Option A: Local Python (`python run.py`)

```bash
python run.py
```

This starts:

- FastAPI backend: <http://127.0.0.1:8000> (Swagger docs at <http://127.0.0.1:8000/docs>)
- Streamlit dashboard: <http://127.0.0.1:8501>

The launcher waits until the backend responds, starts Streamlit with `API_BASE_URL` pointed at the backend,
prints both URLs, and stops both processes on Ctrl+C. Optional flags: `--api-port`, `--streamlit-port`,
`--backend-only`, `--frontend-only`. This needs Ollama installed and the model pulled (sections 13 and 14).

**Verified in this environment:** `python run.py` started both processes; `/`, `/docs` and `/_stcore/health`
returned HTTP 200; a simulated interrupt shut the child server down cleanly (exit code 0) and freed the port.

### Option B: Docker Compose (`docker compose up`)

Docker is optional. With Docker installed you do not need Python, Ollama, or the model on your machine.

```bash
docker compose up --build
```

This starts four containers:

| Service | What it does | URL |
|---|---|---|
| `ollama` | Local LLM runtime (image `ollama/ollama`) | <http://127.0.0.1:11434> |
| `ollama-pull` | One-time job that downloads `qwen2.5:3b` into a shared volume, then exits | — |
| `backend` | FastAPI app; ingests the Excel file into `./data/support_tickets.db` on startup | <http://127.0.0.1:8000> (docs: `/docs`) |
| `frontend` | Streamlit dashboard; talks to `http://backend:8000` inside the network | <http://127.0.0.1:8501> |

The backend waits until the model pull finishes, and the frontend waits until the backend is healthy.
The first run downloads the Python base image, the Ollama image and the ~2 GB model, so it takes several
minutes. Later runs reuse the cached images and the `ollama_models` volume.

Useful commands:

```bash
docker compose ps                 # show container status
docker compose logs -f backend    # follow backend logs
docker compose down               # stop everything (keeps the model volume and ./data database)
docker compose down -v            # stop and also delete the model volume (next run re-downloads the model)
```

To use another model, set `OLLAMA_MODEL` before starting (for example `OLLAMA_MODEL=llama3.2:3b docker compose up`).
The dashboard reads `API_BASE_URL=http://backend:8000`; the backend reads `OLLAMA_BASE_URL=http://ollama:11434`.
The SQLite database is written to `./data/support_tickets.db` on the host through a bind mount.

## 17. Separate API and UI Startup (debugging)

Terminal 1 — backend:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — frontend (set `API_BASE_URL` if the API runs elsewhere):

```bash
API_BASE_URL=http://127.0.0.1:8000 python -m streamlit run frontend/dashboard.py --server.port 8501
```

On first startup the backend automatically creates `data/support_tickets.db` and ingests the workbook.

## 18. REST API Endpoints

Interactive documentation: <http://127.0.0.1:8000/docs>

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API name and endpoint list |
| GET | `/health` | API status, database availability, ingestion status, LLM availability |
| POST | `/query` | Ask a natural language question (`{"question": "..."}`) |
| GET | `/anomalies` | Detected anomalies; optional `severity` (`high`/`medium`), `anomaly_type`, `as_of` (ISO datetime) |
| GET | `/tickets` | Paginated tickets; `page`, `page_size`, `category`, `priority`, `status`, `agent_id`, `search`, `sort_by`, `sort_order` |
| GET | `/analytics/summary` | Dashboard metrics and breakdowns |
| POST | `/ingest` | Safe re-ingestion; optional body `{"force": true}` |

### GET /health (actual response excerpt)

```json
{
  "status": "ok",
  "api": "ok",
  "database": {"available": true, "path": "D:\\ai intern\\data\\support_tickets.db"},
  "ingestion": {"ingested": true, "ticket_count": 500, "summary": {"source_file": "AI_Intern_support_tickets.xlsx", "sheet_name": "in", "valid_records": 500}},
  "llm": {"provider": "ollama", "model": "qwen2.5:3b", "available": false, "query_available": false, "error": "Ollama is not reachable at http://localhost:11434: ..."},
  "natural_language_query_available": false
}
```

### POST /query

Request: `{"question": "How many critical tickets are unresolved?"}`

Actual response when Ollama is unavailable (verified):

```json
{
  "detail": {
    "error_type": "llm_unavailable",
    "message": "Natural language query is unavailable: Could not reach Ollama at http://localhost:11434: ..."
  }
}
```
HTTP 503.

Actual response from the live app with Ollama + `qwen2.5:3b` running (verified over HTTP, HTTP 200):

```json
{
  "question": "How many critical tickets are unresolved?",
  "interpretation": {
    "operation": "count",
    "metric": "ticket_count",
    "filters": [
      {"field": "priority", "operator": "eq", "value": "Critical"},
      {"field": "status", "operator": "neq", "value": "Resolved"}
    ],
    "group_by": null, "having": null, "sort_by": null, "sort_order": null, "limit": null
  },
  "answer": "There are 31 tickets matching priority = Critical, status != Resolved.",
  "data": [{"ticket_count": 31}],
  "applied_filters": ["priority = Critical", "status != Resolved"],
  "matched_tickets": 31,
  "notes": [],
  "execution_time_ms": 3360.2
}
```

### GET /anomalies (actual, `as_of=2024-04-01T00:00:00`)

```json
{
  "total_anomalies": 101,
  "filtered_count": 101,
  "by_severity": {"high": 91, "medium": 10},
  "by_type": {"long_resolution_time": 21, "unresolved_high_priority": 80, "long_response_time": 0},
  "anomalies": [
    {
      "ticket_id": "TKT-108",
      "anomaly_type": "long_resolution_time",
      "severity": "high",
      "description": "Resolution time of 119.7 hrs exceeds the IQR upper threshold of 48.1 hrs (Q3=22.9 hrs, IQR=16.8 hrs, multiplier=1.5).",
      "metric_value": 119.7,
      "threshold": 48.15,
      "recommendation": "Review the ticket for process bottlenecks and confirm whether the long resolution time was justified."
    }
  ],
  "thresholds": {
    "long_resolution_time": {"method": "IQR", "stats": {"q1": 6.15, "q3": 22.95, "iqr": 16.8, "upper_threshold": 48.15, "extreme_threshold": 73.35, "sample_size": 327}},
    "unresolved_high_priority": {"method": "age_threshold", "age_threshold_hrs": 24.0, "priorities": ["High", "Critical"]},
    "long_response_time": {"method": "IQR", "stats": {"q1": 1.4, "q3": 3.9, "iqr": 2.5, "upper_threshold": 7.65, "extreme_threshold": 11.4, "sample_size": 500}}
  }
}
```
(The real response lists all 101 anomaly objects.)

### GET /tickets (actual excerpt, `page=1&page_size=2`)

```json
{
  "total": 500, "page": 1, "page_size": 2, "total_pages": 250,
  "tickets": [
    {"ticket_id": "TKT-001", "created_at": "2024-02-05 11:14:00", "category": "General", "priority": "Low",
     "status": "Resolved", "response_time_hrs": 3.7, "resolution_time_hrs": 7.8, "agent_id": "AGT-03",
     "customer_rating": 4.0, "issue_summary": "Request for product documentation"}
  ]
}
```

### GET /analytics/summary (actual values)

```json
{
  "summary": {
    "total_tickets": 500, "open_tickets": 111, "resolved_tickets": 327, "escalated_tickets": 62,
    "unresolved_tickets": 173, "critical_tickets": 55, "resolution_rate_pct": 65.4,
    "average_response_time_hrs": 2.62, "average_resolution_time_hrs": 19.16,
    "average_customer_rating": 3.75, "rated_tickets": 327,
    "date_range": {"min": "2024-01-01 08:54:00", "max": "2024-03-30 18:06:00"}
  },
  "tickets_by_category": [
    {"category": "General", "ticket_count": 189},
    {"category": "Billing", "ticket_count": 159},
    {"category": "Technical", "ticket_count": 152}
  ],
  "monthly_distribution": [
    {"month": "2024-01", "ticket_count": 165},
    {"month": "2024-02", "ticket_count": 147},
    {"month": "2024-03", "ticket_count": 188}
  ]
}
```
(The real response also contains by_priority, by_status, by_agent, agent_performance,
lowest/highest rated agents, top_performing_agents and resolution_time_by_category.)

### POST /ingest (actual when workbook unchanged)

```json
{
  "source_file": "AI_Intern_support_tickets.xlsx", "sheet_name": "in", "skipped": true,
  "message": "Workbook unchanged since last ingestion; existing records kept.",
  "total_rows_read": 500, "successful_insertions": 500
}
```

Send `{"force": true}` to re-read and atomically replace the stored tickets.

## 19. Example Natural Language Questions

All assessment sample questions are supported, including:

1. How many tickets are currently open?
2. How many critical tickets are unresolved?
3. Which agent resolved the most tickets this month?
4. Which agent has the lowest average customer rating?
5. What is the average customer rating for Technical category tickets?
6. Show all Critical tickets not resolved within 12 hours.
7. What is the average resolution time for Billing tickets?
8. Which category has the highest number of tickets?
9. How many tickets are escalated?
10. Show agents with average customer ratings below 3.
11. What is the average response time?
12. Which agent handled the most tickets?
13. Show unresolved High priority tickets.
14. What are the top five slowest resolved tickets?
15. Compare resolution times across categories.

Plus date questions such as "How many tickets were created last month?", "How many tickets in the latest
month?", "Show tickets created between 2024-02-01 and 2024-02-10", and explicit-date queries.

## 20. Example Responses Based on the Actual Dataset

> **How these were produced:** Verified live with a real local Ollama instance (v0.40.22) running the
> configured model `qwen2.5:3b` on 2026-12-15. Each question was sent through the real pipeline
> (Ollama → Pydantic validation → Pandas executor → answer). All 15 returned HTTP 200 with the correct
> interpretation and answer; warm requests took roughly 3–4 seconds each (a cold-start request after an
> Ollama restart took 5.9s). The automated test suite uses the same flow with mocked Ollama responses.

| Question | Real-model computed answer |
|---|---|
| How many tickets are currently open? | There are **111** tickets matching status = Open. |
| How many critical tickets are unresolved? | There are **31** tickets matching priority = Critical, status != Resolved. |
| Which agent resolved the most tickets this month? | Correctly applies `this_month` (2026-12-01 to 2026-12-31): **no tickets match** because the dataset is from 2024; the note explains the reference window and suggests `latest_month` or an explicit range. Asking **"which agent resolved the most tickets in the latest month?"** returns **AGT-01**, **16** resolved tickets (March 2024). |
| Which agent has the lowest average customer rating? | **AGT-08** — average rating **3.48** (25 rated tickets). AGT-11 is tied at 3.48 on 29 rated tickets. |
| What is the average customer rating for Technical category tickets? | **3.74**, based on 104 rated Technical tickets. |
| Show all Critical tickets not resolved within 12 hours. | **3** Critical tickets with `resolution_time_hrs > 12`: TKT-238 (53.4h), TKT-255 (66.6h), TKT-446 (60.6h) — returned as a list/table. |
| What is the average resolution time for Billing tickets? | **16.33 hours**, based on 101 resolved Billing tickets with recorded resolution times. |
| Which category has the highest number of tickets? | **General** — **189** tickets (all 3 categories returned). |
| How many tickets are escalated? | There are **62** tickets matching status = Escalated. |
| Show agents with average customer ratings below 3. | No agent group has average customer rating < 3 (lowest is 3.48). |
| What is the average response time? | **2.62 hours**, based on 500 tickets. |
| Which agent handled the most tickets? | **AGT-09** — **50** tickets. |
| Show unresolved High priority tickets. | **49** tickets matching priority = High, status != Resolved (returned as a 49-row table). |
| What are the top five slowest resolved tickets? | 5 rows: TKT-108 (119.7h), TKT-369 (119.6h), TKT-130 (114.3h), TKT-466 (100.4h), TKT-409 (96.5h). |
| Compare resolution times across categories. | 3 groups: Technical 20.59h (104 tickets), General 20.28h (122), Billing 16.33h (101). |

Additional verified analytics from `/analytics/summary` and `/anomalies`:
- Top performer by resolved tickets: **AGT-09** (50 tickets, 37 resolved, avg rating 3.81, avg resolution 13.62h).
- Monthly volume: Jan 2024 = 165, Feb 2024 = 147, Mar 2024 = 188.
- Anomalies (as of 2024-04-01): **101 total** — 21 long resolution times, 80 unresolved High/Critical tickets,
  0 long response times (max response time 5.0h is below the 7.65h IQR threshold); 91 high, 10 medium.

## 21. Anomaly Detection Methodology

All thresholds are configurable through environment variables (see `.env.example`) and returned in the
`/anomalies` response so results are explainable.

1. **Abnormally long resolution times (IQR)**
   - Uses only `Resolved` tickets with a non-null `resolution_time_hrs` (327 tickets in this dataset).
   - `Q1 = 6.15h`, `Q3 = 22.95h`, `IQR = 16.8h`, `upper = Q3 + 1.5 × IQR = 48.15h`.
   - Flags tickets above `upper` (21 tickets). Severity `high` if above `Q3 + 3 × IQR = 73.35h`, else `medium`.
2. **Unresolved high-priority tickets (age threshold)**
   - Priority is `High` or `Critical`, status is not `Resolved`, age (`reference_time - created_at`)
     exceeds 24 hours (configurable).
   - Reference time defaults to current system time; `as_of` can be passed to `/anomalies` for reproducible results.
   - Severity `high` for Critical tickets or age > 2 × threshold, otherwise `medium`.
   - As of 2024-04-01: 80 tickets flagged.
3. **Abnormally long response times (IQR)**
   - Same IQR rule on `response_time_hrs` over all tickets: `Q1 = 1.4h`, `Q3 = 3.9h`, `IQR = 2.5h`,
     `upper = 7.65h`. The dataset maximum is 5.0h, so **0 tickets** are flagged — an honest, explainable result.

Each anomaly includes `ticket_id`, `anomaly_type`, `severity`, `description`, `metric_name`, `metric_value`,
`threshold`, `recommendation`, plus category/priority/agent context.

## 22. Testing Instructions

```bash
python -m pytest -q
```

Result in this environment: **81 passed** (LLM responses are mocked; no Ollama needed).

| File | Tests | Focus |
|---|---|---|
| `tests/test_ingestion.py` | 10 | Actual workbook load/sheet selection, types/null preservation, missing workbook/columns, header variations, duplicate & invalid row rejection, safe re-ingestion, original file untouched |
| `tests/test_analytics.py` | 8 | Counts, averages with null handling, grouped analytics, agent performance, cross-check against direct Pandas on the real data, relative/explicit date filtering |
| `tests/test_queries.py` | 39 | Pydantic allowlist validation (incl. injection-style bad fields/operators), alias normalization, mocked LLM parsing, retry-on-invalid, 503/422 paths, executor results vs Pandas, `having`, date presets, service flow, date-phrase and unjustified-`having` guardrails |
| `tests/test_anomalies.py` | 8 | Controlled IQR fixtures, age boundary tests, severity rules, configurable thresholds, real-dataset expected counts, `as_of` reproducibility |
| `tests/test_api.py` | 16 | `/health` (LLM up/down/no data), `/query` success + 503 + 422, `/anomalies` + filters + `as_of`, `/tickets` pagination/filters/search/sorting/validation, `/analytics/summary`, `/ingest`, no-data 503, OpenAPI paths |

**Mocked vs real LLM:** all 81 automated tests are mocked-LLM tests, so `pytest` never needs Ollama.
In addition, a **real-LLM manual integration verification was executed on 2026-12-15** with Ollama v0.40.22
and `qwen2.5:3b`: all 15 assessment sample questions returned correct answers over the live `POST /query`
endpoint (HTTP 200, ~3–4s per warm request). The first real-model run exposed four small-model issues that
were fixed before the final run: a dropped `this month` filter, a raw column placed in `metric` for a list
question, `count` chosen for a "show tickets" question, and `having: eq 1` used to mean "top 1". Fixes are
in the prompt plus deterministic guardrails in `app/core/query_parser.py`; the 15-question run and live HTTP
checks were repeated after the fixes and all passed. To verify on your machine:

```bash
ollama pull qwen2.5:3b
python run.py
# in another terminal:
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Which agent has the lowest average customer rating?"}'
```

## 23. Known Limitations

- **Small local model reliability.** Verified with `qwen2.5:3b` only. This model occasionally slips on
  phrasing (it once dropped "this month", picked `count` for "show tickets", put a raw column in `metric`,
  and used `having: eq 1` for "most"). Prompt rules and deterministic guardrails now cover these cases, and
  validation retries once before returning a clear 422, but a different model or unusual phrasing could still
  need prompt tuning. `app/core/query_parser.py` is the file to adjust; never add hardcoded answers.
- **Cold-start latency.** The first request after the model is unloaded can take longer while Ollama loads
  it. `LLM_TIMEOUT_SECONDS` therefore defaults to 120 (a cold restart measured 5.9s here; the first ever
  load was slower). Keep the model warm or use the default timeout.
- **No resolution timestamp.** The dataset has `created_at` and `resolution_time_hrs` but no `resolved_at`.
  Questions about tickets "resolved in a period" are therefore approximated by `created_at`. This is stated
  in the UI/README and prompt.
- **Relative dates use the system date by default.** The dataset is historical (Jan–Mar 2024), so "this month"
  relative to today legitimately returns zero rows; the answer explains this and notes the `latest_month` /
  `latest_week` presets for dataset-relative questions. Set `REFERENCE_TIME` to fix the reference date.
- **"Not resolved within 12 hours"** is interpreted as `resolution_time_hrs > 12` for resolved tickets;
  unresolved tickets have a null resolution time and therefore are not in that list (use an "unresolved"
  question for them).
- **Ties in grouped queries** are broken by field name (e.g. AGT-08 and AGT-11 both average 3.48; AGT-08 is
  returned first because of alphabetical tie-breaking).
- **In-memory Pandas execution per request** is appropriate for 500–100k rows; a much larger dataset would
  move filters/aggregations into SQL.
- **Single-process SQLite** without concurrent-writer handling; fine for this assessment's usage.
- **Streamlit UI** was checked in a real Chrome browser (Playwright, 1500px-wide viewport) against live
  Ollama: all four pages rendered with no Streamlit exceptions or console errors; AI Assistant answered two
  live questions; anomaly severity/type filters, Inspect selector, Ticket Explorer search/pagination/ticket
  lookup all worked. Narrower viewports were not tested in a browser; wide tables scroll horizontally.
- **Anomaly table text:** the Detailed Anomaly Records table shows a short reason and a shortened
  recommendation for width; the full reason, metric, threshold and recommendation appear in the
  "Inspect an Anomaly" panel below the table.
- **Docker first run is slow and CPU-only.** `docker compose up --build` downloads the Ollama image and the
  ~2 GB `qwen2.5:3b` model once, so the first natural-language question can take noticeably longer than a
  local install. The Compose file does not reserve a GPU; on machines with an NVIDIA GPU, add a `deploy`
  reservation or install Ollama locally and use option A if fast responses matter. If port 8000, 8501 or
  11434 is already in use on the host, stop the local service or change the mapped port in
  `docker-compose.yml`.

## 24. Future Improvements

- Evaluate additional local models / more question phrasings against the prompt and guardrails (larger
  models or JSON-schema-constrained decoding may reduce the need for guardrails).
- Add query history and CSV/Excel export of results (P2).
- Support compound boolean filters (AND/OR) for imperfect phrasings like "not resolved within 12 hours"
  including unresolved tickets.
- Add an optional `resolved_at` derivation/ingestion rule if a future dataset provides resolution timestamps.
- Add per-agent drill-down charts and heatmaps to the dashboard.
- Add caching for `/analytics/summary` and `/anomalies` if the dataset grows.
