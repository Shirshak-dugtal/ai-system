"""Shared pytest fixtures. All automated tests use mock LLM responses."""
from pathlib import Path

import pandas as pd
import pytest

from app.config import settings
from app.data import database

ROOT = Path(__file__).resolve().parent.parent
ACTUAL_WORKBOOK = ROOT / "AI_Intern_support_tickets.xlsx"


@pytest.fixture()
def actual_workbook() -> Path:
    if not ACTUAL_WORKBOOK.exists():
        pytest.skip("Assessment workbook AI_Intern_support_tickets.xlsx not found in project root")
    return ACTUAL_WORKBOOK


@pytest.fixture()
def isolated_db(tmp_path, monkeypatch):
    """Point the app at a temporary SQLite database and the actual workbook."""
    db_path = tmp_path / "test_support.db"
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "excel_path", ACTUAL_WORKBOOK)
    monkeypatch.setattr(settings, "reference_time", None)
    monkeypatch.setattr(settings, "iqr_multiplier", 1.5)
    monkeypatch.setattr(settings, "iqr_extreme_multiplier", 3.0)
    monkeypatch.setattr(settings, "unresolved_high_priority_age_hrs", 24.0)
    database.init_db(db_path)
    return db_path


@pytest.fixture()
def ingested_db(isolated_db, actual_workbook):
    """Isolated database populated from the actual assessment workbook."""
    from app.data.ingestion import ingest_workbook

    ingest_workbook(workbook=actual_workbook, db_path=isolated_db, force=True)
    return isolated_db


def build_fixture_workbook(path: Path, rows: list[dict], sheet_name: str = "Tickets",
                           headers: list[str] | None = None) -> Path:
    """Create a small Excel fixture workbook for ingestion tests (test-only data)."""
    df = pd.DataFrame(rows)
    if headers is not None:
        df.columns = headers
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=False)
    return path


@pytest.fixture()
def fixture_rows() -> list[dict]:
    """Small deterministic ticket fixture covering valid, invalid and duplicate rows."""
    return [
        # valid resolved ticket
        {"ticket_id": "TKT-001", "created_at": "2024-01-10 09:00:00", "category": "Billing",
         "priority": "High", "status": "Resolved", "response_time_hrs": 2.0,
         "resolution_time_hrs": 10.0, "agent_id": "AGT-01", "customer_rating": 4.0,
         "issue_summary": "Invoice question"},
        # valid unresolved ticket (nulls in optional columns must be preserved as null)
        {"ticket_id": "TKT-002", "created_at": "2024-01-11 10:00:00", "category": "Technical",
         "priority": "Critical", "status": "Open", "response_time_hrs": 4.5,
         "resolution_time_hrs": None, "agent_id": "AGT-02", "customer_rating": None,
         "issue_summary": "Dashboard down"},
        # valid escalated ticket
        {"ticket_id": "TKT-003", "created_at": "2024-01-12 11:30:00", "category": "General",
         "priority": "Low", "status": "Escalated", "response_time_hrs": 1.0,
         "resolution_time_hrs": None, "agent_id": "AGT-01", "customer_rating": None,
         "issue_summary": "How to export data"},
        # duplicate ticket id
        {"ticket_id": "TKT-001", "created_at": "2024-01-13 12:00:00", "category": "Billing",
         "priority": "Low", "status": "Open", "response_time_hrs": 1.5,
         "resolution_time_hrs": None, "agent_id": "AGT-03", "customer_rating": None,
         "issue_summary": "Duplicate row"},
        # invalid priority
        {"ticket_id": "TKT-004", "created_at": "2024-01-14 12:00:00", "category": "Billing",
         "priority": "Urgent", "status": "Open", "response_time_hrs": 1.5,
         "resolution_time_hrs": None, "agent_id": "AGT-03", "customer_rating": None,
         "issue_summary": "Bad priority"},
        # invalid created_at
        {"ticket_id": "TKT-005", "created_at": "not-a-date", "category": "Technical",
         "priority": "Low", "status": "Open", "response_time_hrs": 1.5,
         "resolution_time_hrs": None, "agent_id": "AGT-03", "customer_rating": None,
         "issue_summary": "Bad date"},
        # rating out of range and invalid status
        {"ticket_id": "TKT-006", "created_at": "2024-01-15 12:00:00", "category": "Technical",
         "priority": "Low", "status": "Pending", "response_time_hrs": 1.5,
         "resolution_time_hrs": 5.0, "agent_id": "AGT-03", "customer_rating": 9,
         "issue_summary": "Bad rating"},
        # missing ticket id
        {"ticket_id": None, "created_at": "2024-01-16 12:00:00", "category": "General",
         "priority": "Low", "status": "Open", "response_time_hrs": 1.5,
         "resolution_time_hrs": None, "agent_id": "AGT-03", "customer_rating": None,
         "issue_summary": "No id"},
    ]
