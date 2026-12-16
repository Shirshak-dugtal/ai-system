"""Pydantic request/response schemas for the REST API."""
from typing import Any, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural language question about the support tickets")


class QueryResponse(BaseModel):
    question: str
    interpretation: dict[str, Any]
    answer: str
    data: list[dict[str, Any]]
    applied_filters: list[str] = []
    matched_tickets: int = 0
    notes: list[str] = []
    execution_time_ms: float


class TicketRecord(BaseModel):
    ticket_id: str
    created_at: Optional[str] = None
    category: Optional[str] = None
    priority: Optional[str] = None
    status: Optional[str] = None
    response_time_hrs: Optional[float] = None
    resolution_time_hrs: Optional[float] = None
    agent_id: Optional[str] = None
    customer_rating: Optional[float] = None
    issue_summary: Optional[str] = None


class TicketListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    tickets: list[TicketRecord]


class AnomalyItem(BaseModel):
    ticket_id: str
    anomaly_type: str
    severity: str
    description: str
    metric_name: str
    metric_value: float
    threshold: float
    recommendation: str
    category: Optional[str] = None
    priority: Optional[str] = None
    agent_id: Optional[str] = None


class AnomalyResponse(BaseModel):
    total_anomalies: int
    filtered_count: int
    by_severity: dict[str, int]
    by_type: dict[str, int]
    anomalies: list[AnomalyItem]
    thresholds: dict[str, Any]


class IngestRequest(BaseModel):
    force: bool = Field(False, description="Re-ingest even if the workbook is unchanged")


class IngestResponse(BaseModel):
    source_file: str
    sheet_name: str
    file_hash: str
    total_rows_read: int
    valid_records: int
    invalid_records: int
    duplicate_records: int
    duplicate_ticket_ids: list[str] = []
    missing_values_by_column: dict[str, int]
    successful_insertions: int
    date_range: dict[str, Optional[str]]
    rejected_rows: list[dict[str, Any]] = []
    skipped: bool = False
    ingested_at: Optional[str] = None
    message: Optional[str] = None


class AnalyticsSummaryResponse(BaseModel):
    summary: dict[str, Any]
    tickets_by_category: list[dict[str, Any]]
    tickets_by_priority: list[dict[str, Any]]
    tickets_by_status: list[dict[str, Any]]
    tickets_by_agent: list[dict[str, Any]]
    agent_performance: list[dict[str, Any]]
    lowest_rated_agents: list[dict[str, Any]]
    highest_rated_agents: list[dict[str, Any]]
    top_performing_agents: list[dict[str, Any]]
    resolution_time_by_category: list[dict[str, Any]]
    monthly_distribution: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    api: str
    database: dict[str, Any]
    ingestion: dict[str, Any]
    llm: dict[str, Any]
    natural_language_query_available: bool
