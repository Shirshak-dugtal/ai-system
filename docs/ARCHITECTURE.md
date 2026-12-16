# Architecture

## Overview

AI Support Intelligence is a small, modular Python application with clear separation between data ingestion,
analytics, LLM query interpretation, query execution, anomaly detection, REST API and frontend.

```mermaid
flowchart LR
    subgraph Client
        ST[Streamlit Dashboard]
    end

    subgraph Backend[FastAPI backend]
        API[routes.py]
        QS[query_service.py]
        QP[query_parser.py]
        QE[query_executor.py]
        LLM[llm.py / Ollama client]
        MET[metrics.py]
        ANO[anomalies.py]
        DB[database.py]
        ING[ingestion.py]
    end

    XL[(AI_Intern_support_tickets.xlsx)] -->|pandas.read_excel + openpyxl| ING
    ING -->|validated rows| DB
    DB -->|tickets table| SQL[(SQLite data/support_tickets.db)]

    ST -->|GET /analytics/summary| API
    ST -->|POST /query| API
    ST -->|GET /anomalies| API
    ST -->|GET /tickets| API
    API --> QS
    API --> MET
    API --> ANO
    API --> DB
    API --> ING
    QS --> QP
    QP -->|JSON intent prompt| LLM
    LLM -->|JSON| QP
    QP -->|validated QueryIntent| QE
    QE -->|pandas filters & metrics| DB
    MET --> DB
    ANO --> DB
```

## Modules

| Module | Responsibility |
|---|---|
| `app/config.py` | Environment settings, reference time, anomaly thresholds |
| `app/data/models.py` | Canonical columns, column aliases, allowlists, metric mappings, date presets |
| `app/data/ingestion.py` | Locate workbook, select sheet, validate/normalize rows, summary, safe re-ingestion |
| `app/data/database.py` | SQLite schema, atomic replace, load DataFrame, metadata, health |
| `app/analytics/metrics.py` | All analytical calculations, null-safe |
| `app/analytics/anomalies.py` | Three explainable detectors and response aggregation |
| `app/core/llm.py` | Ollama `/api/tags` availability check, `/api/chat` JSON generation, JSON extraction |
| `app/core/query_parser.py` | Prompt construction, `QueryIntent`/`QueryFilter`/`MetricFilter` validation, one retry |
| `app/core/query_executor.py` | Date preset resolution, filter application, metric computation, sorting/limits, answer formatting |
| `app/services/query_service.py` | Orchestrates a natural-language question and maps errors to HTTP status codes |
| `app/api/routes.py` | REST endpoints (health, query, anomalies, tickets, analytics summary, ingest) |
| `app/api/schemas.py` | Pydantic request/response models |
| `app/main.py` | FastAPI app, CORS, lifespan (DB init + startup ingestion) |
| `frontend/dashboard.py` | Streamlit pages consuming only REST endpoints |
| `run.py` | Launches uvicorn + Streamlit, waits for readiness, handles shutdown |

## Data Flow

### Ingestion
1. `locate_workbook()` uses `SUPPORT_EXCEL_PATH` (default `AI_Intern_support_tickets.xlsx`) or scans the
   project root for `.xlsx`/`.xls`.
2. `select_sheet()` inspects each sheet with `pandas.ExcelFile(..., engine="openpyxl")` and picks the first
   one containing all required canonical columns (after header normalization). The actual workbook's sheet
   is named `in`.
3. `validate_rows()`:
   - normalizes headers via `COLUMN_ALIASES` (case/space/dash-insensitive);
   - trims strings, converts `created_at` with `pd.to_datetime(errors="coerce")`;
   - validates `category ∈ {Billing, Technical, General}`, `priority ∈ {Low, Medium, High, Critical}`,
     `status ∈ {Open, Resolved, Escalated}` (case-insensitively normalized to Title case);
   - converts numeric fields, keeps blank/NaN as `None`, rejects negative times, non-numeric values,
     ratings outside 1–5, missing required identifiers, and duplicate `ticket_id`s (first occurrence wins);
   - records every rejected row with Excel row index, ticket_id, reasons and raw values.
4. `replace_tickets()` atomically deletes and inserts valid rows in one SQLite transaction.
5. Ingestion summary (row counts, rejections, duplicates, missing counts by column, date range, file hash)
   is stored in `ingestion_meta`. If the file hash is unchanged and the DB has rows, ingestion is skipped
   unless `force=True`.

### Natural language query
1. `answer_question(question)` loads all tickets into a DataFrame and extracts the dataset date range.
2. `parse_question()` builds a system prompt containing allowed fields/operators/metrics/group fields, date
   presets, semantics, examples, reference datetime and dataset date range, then calls
   `client.generate_json(system_prompt, question)`.
3. Ollama is called via `POST {OLLAMA_BASE_URL}/api/chat` with `format: "json"`, `stream: false`,
   `temperature: 0`.
4. `QueryIntent.model_validate(raw)` validates the JSON. Extra keys are forbidden; unknown fields,
   operators, metrics, group fields, sort fields and invalid limits are rejected. Invalid output triggers
   exactly one retry with the validation error appended. A second failure raises `QueryParseError`.
   Deterministic guardrails (`_post_process_intent`) then normalize common small-model slips: an explicitly
   stated date phrase is injected if the model omitted the `created_at` filter, a raw column in `metric` on a
   list/count is folded into `sort_by`/ignored, and `having` is dropped when the question states no numeric
   threshold.
5. `execute_intent()` applies validated filters (including date presets) with Pandas, then:
   - `count`: returns row count;
   - `list`: optional sort and limit (default 100), returns ticket rows;
   - `aggregate`: computes allowlisted metric; optionally groups by `category`/`priority`/`status`/`agent_id`,
     applies optional `having`, sorts, limits, returns grouped rows.
6. `format_answer()` produces a deterministic natural-language answer from the computed result.
7. `query_service` returns `{question, interpretation, answer, data, applied_filters, matched_tickets, notes,
   execution_time_ms}` or raises `QueryServiceError` (422 invalid/execution, 503 LLM unavailable/no data,
   502 other LLM errors).

### Date presets
- Relative to reference time (`REFERENCE_TIME` if set, else current system time): `today`, `yesterday`,
  `this_week`, `last_week`, `this_month`, `last_month`, `last_7_days`, `last_30_days`.
- Relative to the dataset's latest `created_at`: `latest_week` (last 7 calendar days ending at max date),
  `latest_month` (calendar month of max date).
- Explicit: `created_at eq YYYY-MM-DD`, `between [start, end]`, `gt/gte/lt/lte` timestamps.
- Notes in the response explain resolved windows, dataset range, and empty historical results.

### Analytics
- `summary_metrics()` computes totals and averages; `full_analytics()` adds distributions, agent
  performance, lowest/highest rated agents, top performers, resolution-time comparisons by category and
  monthly distribution.
- Null handling: ratings skip nulls; resolution metrics filter to `status == "Resolved"` and non-null
  values; unresolved tickets are never treated as zero.

### Anomaly detection
- `detect_resolution_time_anomalies`: IQR on Resolved tickets with non-null resolution time.
- `detect_unresolved_high_priority_anomalies`: priority High/Critical, status != Resolved, age since
  `created_at` (relative to `as_of` or reference time) > configured hours.
- `detect_response_time_anomalies`: IQR on response times across all tickets.
- Severity: high above extreme IQR threshold; for unresolved tickets, high for Critical or age > 2× threshold,
  medium otherwise. Distribution summaries always include all severity/type keys (zero counts included).

## Concurrency / storage notes

- SQLite connection per operation (`sqlite3.connect`), short-lived, fine for this scale.
- Each API request loads tickets from SQLite into a DataFrame (500 rows); no in-memory cache invalidation
  complexity.
- CORS is open (`*`) for local development; no authentication (assessment scope).
