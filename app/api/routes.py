"""FastAPI routes for AI Support Intelligence."""
import logging
from datetime import datetime
from typing import Any, Literal, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.analytics.anomalies import detect_anomalies
from app.analytics.metrics import full_analytics
from app.api.schemas import (
    AnalyticsSummaryResponse,
    AnomalyResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    TicketListResponse,
    TicketRecord,
)
from app.core.llm import check_llm_availability
from app.data import database
from app.data.ingestion import IngestionError, get_ingestion_status, ingest_workbook
from app.data.models import ALLOWED_CATEGORIES, ALLOWED_PRIORITIES, ALLOWED_STATUSES
from app.services.query_service import QueryServiceError, answer_question

logger = logging.getLogger(__name__)
router = APIRouter()

SORTABLE_TICKET_FIELDS = {
    "ticket_id",
    "created_at",
    "category",
    "priority",
    "status",
    "response_time_hrs",
    "resolution_time_hrs",
    "agent_id",
    "customer_rating",
}


@router.get("/", tags=["meta"])
def root() -> dict[str, Any]:
    return {
        "name": "AI Support Intelligence API",
        "docs": "/docs",
        "health": "/health",
        "endpoints": ["/query", "/anomalies", "/tickets", "/analytics/summary", "/ingest"],
    }


@router.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> dict[str, Any]:
    db_available = database.check_database()
    ingestion = get_ingestion_status() if db_available else {"ingested": False, "ticket_count": 0, "summary": None}
    llm_status = check_llm_availability()
    nl_available = bool(db_available and ingestion.get("ingested") and llm_status.get("query_available"))
    overall = "ok" if (db_available and ingestion.get("ingested")) else "degraded"
    return {
        "status": overall,
        "api": "ok",
        "database": {"available": db_available, "path": str(database._db_path())},
        "ingestion": ingestion,
        "llm": llm_status,
        "natural_language_query_available": nl_available,
    }


@router.post("/query", response_model=QueryResponse, tags=["queries"])
def query(request: QueryRequest) -> dict[str, Any]:
    try:
        return answer_question(request.question)
    except QueryServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error_type": exc.error_type, "message": exc.message},
        ) from exc


@router.get("/anomalies", response_model=AnomalyResponse, tags=["analytics"])
def anomalies(
    severity: Optional[Literal["high", "medium"]] = Query(default=None, description="Filter by severity"),
    anomaly_type: Optional[str] = Query(
        default=None,
        description="Filter by anomaly_type: long_resolution_time, unresolved_high_priority, long_response_time",
    ),
    as_of: Optional[datetime] = Query(
        default=None,
        description="Reference time for unresolved ticket age calculation (ISO datetime). Defaults to current time.",
    ),
) -> dict[str, Any]:
    if not database.count_tickets():
        raise HTTPException(status_code=503, detail="No ticket data available. Run POST /ingest first.")
    df = database.load_tickets_df()
    result = detect_anomalies(df, as_of=as_of, severity=severity, anomaly_type=anomaly_type)
    return result


@router.get("/tickets", response_model=TicketListResponse, tags=["tickets"])
def tickets(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=200),
    category: Optional[str] = Query(default=None),
    priority: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    agent_id: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None, description="Search ticket_id or issue_summary"),
    sort_by: str = Query(default="ticket_id"),
    sort_order: Literal["asc", "desc"] = Query(default="asc"),
) -> dict[str, Any]:
    if sort_by not in SORTABLE_TICKET_FIELDS:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid sort_by '{sort_by}'. Allowed: {sorted(SORTABLE_TICKET_FIELDS)}",
        )
    for name, value, allowed in (
        ("category", category, ALLOWED_CATEGORIES),
        ("priority", priority, ALLOWED_PRIORITIES),
        ("status", status, ALLOWED_STATUSES),
    ):
        if value is not None:
            match = next((a for a in allowed if a.lower() == value.strip().lower()), None)
            if match is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid {name} '{value}'. Allowed: {sorted(allowed)}",
                )

    df = database.load_tickets_df()
    if not df.empty:
        if category is not None:
            df = df[df["category"].str.lower() == category.strip().lower()]
        if priority is not None:
            df = df[df["priority"].str.lower() == priority.strip().lower()]
        if status is not None:
            df = df[df["status"].str.lower() == status.strip().lower()]
        if agent_id is not None:
            df = df[df["agent_id"].astype("string").str.upper() == agent_id.strip().upper()]
        if search:
            needle = search.strip().lower()
            mask = (
                df["ticket_id"].astype("string").str.lower().str.contains(needle, regex=False, na=False)
                | df["issue_summary"].astype("string").str.lower().str.contains(needle, regex=False, na=False)
            )
            df = df[mask]
        df = df.sort_values(sort_by, ascending=(sort_order == "asc"), kind="mergesort", na_position="last")

    total = int(len(df))
    total_pages = (total + page_size - 1) // page_size if total else 0
    start = (page - 1) * page_size
    page_df = df.iloc[start : start + page_size]

    records = []
    for _, row in page_df.iterrows():
        record: dict[str, Any] = {}
        for col in TicketRecord.model_fields:
            value = row[col]
            if pd.isna(value):
                record[col] = None
            elif col == "created_at":
                record[col] = pd.Timestamp(value).isoformat(sep=" ")
            elif col in ("response_time_hrs", "resolution_time_hrs", "customer_rating"):
                record[col] = float(value)
            else:
                record[col] = str(value)
        records.append(record)

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "tickets": records,
    }


@router.get("/analytics/summary", response_model=AnalyticsSummaryResponse, tags=["analytics"])
def analytics_summary() -> dict[str, Any]:
    if not database.count_tickets():
        raise HTTPException(status_code=503, detail="No ticket data available. Run POST /ingest first.")
    return full_analytics(database.load_tickets_df())


@router.post("/ingest", response_model=IngestResponse, tags=["data"])
def ingest(request: Optional[IngestRequest] = None) -> dict[str, Any]:
    force = bool(request.force) if request is not None else False
    try:
        summary = ingest_workbook(force=force)
    except IngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected ingestion error")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc
    return summary
