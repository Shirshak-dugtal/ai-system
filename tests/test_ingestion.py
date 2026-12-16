"""Tests for Excel ingestion, validation, duplicate detection and SQLite storage."""
from pathlib import Path

import pandas as pd
import pytest

from app.data import database
from app.data.ingestion import (
    IngestionError,
    ingest_workbook,
    locate_workbook,
    normalize_columns,
    select_sheet,
    validate_rows,
)
from tests.conftest import build_fixture_workbook


def test_reads_actual_workbook_and_selects_correct_sheet(isolated_db, actual_workbook):
    summary = ingest_workbook(workbook=actual_workbook, db_path=isolated_db, force=True)
    assert summary["source_file"] == "AI_Intern_support_tickets.xlsx"
    assert summary["sheet_name"] == "in"
    assert summary["total_rows_read"] == 500
    assert summary["valid_records"] == 500
    assert summary["invalid_records"] == 0
    assert summary["duplicate_records"] == 0
    assert summary["successful_insertions"] == 500
    assert database.count_tickets(isolated_db) == 500
    assert summary["date_range"]["min"] == "2024-01-01 08:54:00"
    assert summary["date_range"]["max"] == "2024-03-30 18:06:00"


def test_actual_workbook_missing_values_and_types(isolated_db, actual_workbook):
    summary = ingest_workbook(workbook=actual_workbook, db_path=isolated_db, force=True)
    assert summary["missing_values_by_column"]["resolution_time_hrs"] == 173
    assert summary["missing_values_by_column"]["customer_rating"] == 173
    assert summary["missing_values_by_column"]["ticket_id"] == 0

    df = database.load_tickets_df(isolated_db)
    assert len(df) == 500
    assert pd.api.types.is_datetime64_any_dtype(df["created_at"])
    assert pd.api.types.is_float_dtype(df["resolution_time_hrs"])
    assert pd.api.types.is_float_dtype(df["customer_rating"])
    assert set(df["category"].unique()) == {"Billing", "Technical", "General"}
    assert set(df["priority"].unique()) == {"Low", "Medium", "High", "Critical"}
    assert set(df["status"].unique()) == {"Open", "Resolved", "Escalated"}
    assert df["ticket_id"].is_unique

    # Nulls are preserved (not converted to zero) and align with unresolved tickets
    unresolved = df[df["status"] != "Resolved"]
    assert unresolved["resolution_time_hrs"].isna().all()
    assert unresolved["customer_rating"].isna().all()
    resolved = df[df["status"] == "Resolved"]
    assert resolved["resolution_time_hrs"].notna().all()
    assert resolved["customer_rating"].notna().all()


def test_missing_workbook_raises(tmp_path, monkeypatch):
    from app.config import settings

    missing = tmp_path / "missing.xlsx"
    with pytest.raises(IngestionError):
        ingest_workbook(workbook=missing, db_path=tmp_path / "db.sqlite")

    # Directory with no workbook at all
    monkeypatch.setattr(settings, "excel_path", tmp_path / "support_tickets.xlsx")
    with pytest.raises(IngestionError):
        locate_workbook()


def test_normalize_columns_handles_variations():
    raw = pd.DataFrame(columns=["Ticket ID", "Created At", "Priority", "Agent", "Rating", "Issue"])
    normalized, rename_map = normalize_columns(raw)
    assert "ticket_id" in normalized.columns
    assert "created_at" in normalized.columns
    assert "priority" in normalized.columns
    assert "agent_id" in normalized.columns
    assert "customer_rating" in normalized.columns
    assert "issue_summary" in normalized.columns
    assert rename_map["Ticket ID"] == "ticket_id"


def test_missing_required_columns_raises():
    raw = pd.DataFrame({"ticket_id": ["TKT-1"], "priority": ["Low"]})
    with pytest.raises(IngestionError, match="Missing required columns"):
        validate_rows(raw)


def test_sheet_selection_ignores_unrelated_sheet(tmp_path):
    path = tmp_path / "multi_sheet.xlsx"
    notes = pd.DataFrame({"note": ["This sheet is not ticket data"]})
    tickets = pd.DataFrame(
        {
            "ticket_id": ["TKT-001"],
            "created_at": ["2024-01-01 10:00:00"],
            "category": ["Billing"],
            "priority": ["Low"],
            "status": ["Open"],
            "response_time_hrs": [1.0],
            "resolution_time_hrs": [None],
            "agent_id": ["AGT-01"],
            "customer_rating": [None],
            "issue_summary": ["Test"],
        }
    )
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        notes.to_excel(writer, sheet_name="Notes", index=False)
        tickets.to_excel(writer, sheet_name="Tickets", index=False)
    assert select_sheet(path) == "Tickets"


def test_fixture_validation_duplicates_nulls_and_rejections(tmp_path, fixture_rows):
    path = build_fixture_workbook(tmp_path / "fixture.xlsx", fixture_rows)
    summary = ingest_workbook(workbook=path, db_path=tmp_path / "fixture.db", force=True)

    assert summary["total_rows_read"] == 8
    assert summary["valid_records"] == 3
    assert summary["invalid_records"] == 5
    assert summary["duplicate_records"] == 1
    assert summary["duplicate_ticket_ids"] == ["TKT-001"]
    assert summary["successful_insertions"] == 3
    assert summary["date_range"]["min"] == "2024-01-10 09:00:00"
    assert summary["date_range"]["max"] == "2024-01-12 11:30:00"
    # Missing-value counts cover every raw row (valid and rejected), as read from the sheet
    assert summary["missing_values_by_column"]["resolution_time_hrs"] == 6
    assert summary["missing_values_by_column"]["customer_rating"] == 6

    reasons_by_id = {row["ticket_id"] or f"row{row['row_index']}": row["reasons"] for row in summary["rejected_rows"]}
    assert any("duplicate ticket_id" in r for r in reasons_by_id["TKT-001"])
    assert any("invalid priority" in r for r in reasons_by_id["TKT-004"])
    assert any("invalid created_at" in r for r in reasons_by_id["TKT-005"])
    tkt6_reasons = reasons_by_id["TKT-006"]
    assert any("invalid status" in r for r in tkt6_reasons)
    assert any("customer_rating out of range" in r for r in tkt6_reasons)
    assert any("missing ticket_id" in r for k, r in reasons_by_id.items() if k.startswith("row"))

    # Each rejected row is recorded with its Excel row index and reasons
    assert all(row["row_index"] >= 2 for row in summary["rejected_rows"])

    df = database.load_tickets_df(tmp_path / "fixture.db")
    assert sorted(df["ticket_id"]) == ["TKT-001", "TKT-002", "TKT-003"]
    tkt2 = df[df["ticket_id"] == "TKT-002"].iloc[0]
    assert pd.isna(tkt2["resolution_time_hrs"]) and pd.isna(tkt2["customer_rating"])


def test_validation_accepts_header_variations(tmp_path, fixture_rows):
    path = build_fixture_workbook(
        tmp_path / "headers.xlsx",
        fixture_rows[:2],
        headers=["Ticket ID", "Created At", "Category", "Priority", "Status",
                 "Response Time Hrs", "Resolution Time Hrs", "Agent", "Rating", "Issue Summary"],
    )
    valid, rejected, duplicates = validate_rows(pd.read_excel(path, sheet_name="Tickets", engine="openpyxl"))
    assert len(valid) == 2
    assert rejected == []
    assert duplicates == []
    assert valid[0]["ticket_id"] == "TKT-001"


def test_reingestion_is_safe_and_skips_unchanged_workbook(tmp_path, fixture_rows):
    path = build_fixture_workbook(tmp_path / "reingest.xlsx", fixture_rows[:3])
    db = tmp_path / "reingest.db"

    first = ingest_workbook(workbook=path, db_path=db)
    assert first["skipped"] is False
    assert database.count_tickets(db) == 3

    second = ingest_workbook(workbook=path, db_path=db)
    assert second["skipped"] is True
    assert second["message"]
    assert database.count_tickets(db) == 3

    forced = ingest_workbook(workbook=path, db_path=db, force=True)
    assert forced["skipped"] is False
    assert database.count_tickets(db) == 3

    # Change the workbook: fewer rows -> DB reflects the new validated content
    build_fixture_workbook(path, fixture_rows[:2])
    third = ingest_workbook(workbook=path, db_path=db)
    assert third["skipped"] is False
    assert third["total_rows_read"] == 2
    assert database.count_tickets(db) == 2


def test_original_workbook_is_not_modified(isolated_db, actual_workbook):
    before = actual_workbook.read_bytes()
    ingest_workbook(workbook=actual_workbook, db_path=isolated_db, force=True)
    assert actual_workbook.read_bytes() == before
