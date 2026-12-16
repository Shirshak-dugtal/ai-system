"""Tests for analytical functions, including null handling and date filtering."""
import pandas as pd
import pytest

from app.analytics import metrics
from app.core.query_executor import apply_filters, resolve_date_preset
from app.core.query_parser import QueryFilter, QueryIntent
from app.data import database


@pytest.fixture()
def sample_df():
    return pd.DataFrame(
        {
            "ticket_id": ["T1", "T2", "T3", "T4", "T5", "T6"],
            "created_at": pd.to_datetime(
                ["2024-01-05 10:00", "2024-01-20 10:00", "2024-02-02 10:00",
                 "2024-02-10 10:00", "2024-02-15 10:00", "2024-03-01 10:00"]
            ),
            "category": ["Billing", "Billing", "Technical", "Technical", "General", "General"],
            "priority": ["High", "Low", "Critical", "Medium", "Low", "High"],
            "status": ["Resolved", "Resolved", "Open", "Resolved", "Escalated", "Resolved"],
            "response_time_hrs": [2.0, 4.0, 1.0, 3.0, 5.0, 3.0],
            "resolution_time_hrs": [10.0, 20.0, None, 30.0, None, 40.0],
            "agent_id": ["AGT-01", "AGT-02", "AGT-01", "AGT-02", "AGT-01", "AGT-02"],
            "customer_rating": [4.0, None, None, 2.0, None, 5.0],
            "issue_summary": ["a", "b", "c", "d", "e", "f"],
        }
    )


def test_basic_counts(sample_df):
    assert metrics.total_tickets(sample_df) == 6
    assert metrics.open_tickets(sample_df) == 1
    assert metrics.resolved_tickets(sample_df) == 4
    assert metrics.escalated_tickets(sample_df) == 1
    assert metrics.critical_tickets(sample_df) == 1
    assert metrics.unresolved_tickets(sample_df) == 2


def test_averages_ignore_nulls_and_unresolved(sample_df):
    # Ratings present: 4, 2, 5 -> 11/3
    assert metrics.average_customer_rating(sample_df) == pytest.approx(round(11 / 3, 2))
    # Resolution only for Resolved: 10, 20, 30, 40 -> 25 (unresolved excluded, not zero)
    assert metrics.average_resolution_time(sample_df) == pytest.approx(25.0)
    # Response over all 6 tickets: 18/6 = 3
    assert metrics.average_response_time(sample_df) == pytest.approx(3.0)


def test_all_invalid_rating_returns_none(sample_df):
    df = sample_df.copy()
    df["customer_rating"] = None
    assert metrics.average_customer_rating(df) is None


def test_grouped_counts_and_agent_performance(sample_df):
    by_cat = {r["category"]: r["ticket_count"] for r in metrics.tickets_by_category(sample_df)}
    assert by_cat == {"Billing": 2, "Technical": 2, "General": 2}
    by_priority = {r["priority"]: r["ticket_count"] for r in metrics.tickets_by_priority(sample_df)}
    assert by_priority == {"High": 2, "Low": 2, "Critical": 1, "Medium": 1}
    by_status = {r["status"]: r["ticket_count"] for r in metrics.tickets_by_status(sample_df)}
    assert by_status == {"Resolved": 4, "Open": 1, "Escalated": 1}

    perf = {r["agent_id"]: r for r in metrics.agent_performance(sample_df)}
    assert perf["AGT-01"]["ticket_count"] == 3
    assert perf["AGT-01"]["resolved_tickets"] == 1
    assert perf["AGT-01"]["average_resolution_time_hrs"] == 10.0
    assert perf["AGT-01"]["average_customer_rating"] == 4.0
    assert perf["AGT-02"]["average_customer_rating"] == 3.5  # (2 + 5) / 2
    assert perf["AGT-02"]["average_resolution_time_hrs"] == 30.0  # (20 + 40) / 2


def test_lowest_and_highest_rated_agents(sample_df):
    lowest = metrics.lowest_rated_agents(sample_df)
    assert lowest[0]["agent_id"] == "AGT-02"
    highest = metrics.highest_rated_agents(sample_df)
    assert highest[0]["agent_id"] == "AGT-01"


def test_resolution_time_by_category_and_monthly(sample_df):
    res = {r["category"]: r for r in metrics.resolution_time_by_category(sample_df)}
    assert res["Billing"]["average_resolution_time_hrs"] == 15.0
    assert res["Technical"]["average_resolution_time_hrs"] == 30.0
    assert res["General"]["average_resolution_time_hrs"] == 40.0
    assert res["Billing"]["resolved_tickets"] == 2

    monthly = {r["month"]: r["ticket_count"] for r in metrics.monthly_distribution(sample_df)}
    assert monthly == {"2024-01": 2, "2024-02": 3, "2024-03": 1}


def test_analytics_match_direct_pandas_on_actual_data(ingested_db):
    df = database.load_tickets_df(ingested_db)
    summary = metrics.summary_metrics(df)
    assert summary["total_tickets"] == len(df) == 500
    assert summary["open_tickets"] == int((df["status"] == "Open").sum()) == 111
    assert summary["resolved_tickets"] == int((df["status"] == "Resolved").sum()) == 327
    assert summary["escalated_tickets"] == int((df["status"] == "Escalated").sum()) == 62
    assert summary["critical_tickets"] == int((df["priority"] == "Critical").sum()) == 55
    assert summary["average_response_time_hrs"] == round(df["response_time_hrs"].mean(), 2)
    resolved = df[df["status"] == "Resolved"]
    assert summary["average_resolution_time_hrs"] == round(resolved["resolution_time_hrs"].mean(), 2)
    assert summary["average_customer_rating"] == round(df["customer_rating"].dropna().mean(), 2)

    # Spot-check grouped agent result against direct pandas
    perf = {r["agent_id"]: r for r in metrics.agent_performance(df)}
    for agent, group in df.groupby("agent_id"):
        assert perf[agent]["ticket_count"] == len(group)
        expected_rating = group["customer_rating"].dropna().mean()
        assert perf[agent]["average_customer_rating"] == pytest.approx(round(expected_rating, 2))


def test_date_filtering_relative_and_explicit():
    df = pd.DataFrame(
        {
            "ticket_id": ["T1", "T2", "T3", "T4"],
            "created_at": pd.to_datetime(["2024-01-05", "2024-01-20", "2024-02-02", "2024-02-10"]),
            "category": ["Billing"] * 4,
            "priority": ["Low"] * 4,
            "status": ["Open"] * 4,
            "response_time_hrs": [1.0] * 4,
            "resolution_time_hrs": [None] * 4,
            "agent_id": ["AGT-01"] * 4,
            "customer_rating": [None] * 4,
            "issue_summary": ["x"] * 4,
        }
    )
    import datetime as dt

    ref = dt.datetime(2024, 2, 15, 12, 0)
    # this_month in Feb 2024 -> T3, T4
    filtered, _, notes = apply_filters(
        df, [QueryFilter(field="created_at", operator="date_range", value="this_month")], reference_time=ref
    )
    assert sorted(filtered["ticket_id"]) == ["T3", "T4"]
    assert any("2024-02-01" in n for n in notes)

    # last_month -> Jan 2024 -> T1, T2
    filtered, _, _ = apply_filters(
        df, [QueryFilter(field="created_at", operator="date_range", value="last_month")], reference_time=ref
    )
    assert sorted(filtered["ticket_id"]) == ["T1", "T2"]

    # explicit date range
    filtered, _, _ = apply_filters(
        df, [QueryFilter(field="created_at", operator="between", value=["2024-01-15", "2024-02-05"])]
    )
    assert sorted(filtered["ticket_id"]) == ["T2", "T3"]

    # exact day
    filtered, _, _ = apply_filters(
        df, [QueryFilter(field="created_at", operator="eq", value="2024-02-02")]
    )
    assert list(filtered["ticket_id"]) == ["T3"]

    # Historical data vs current reference date -> empty result is explained, not fabricated
    filtered, _, notes = apply_filters(
        df, [QueryFilter(field="created_at", operator="date_range", value="this_month")]
    )
    assert len(filtered) == 0
    assert any("No tickets fall in that window" in n for n in notes)

    # latest_month uses the dataset's latest date (Feb 2024 -> T3, T4)
    filtered, _, notes = apply_filters(
        df, [QueryFilter(field="created_at", operator="date_range", value="latest_month")]
    )
    assert sorted(filtered["ticket_id"]) == ["T3", "T4"]
    assert any("latest_month" in n for n in notes)

    # latest_week: dataset max is 2024-02-10 -> 2024-02-04..2024-02-10 -> T4 only
    start, end = resolve_date_preset("latest_week", dataset_max=df["created_at"].max())
    assert start == pd.Timestamp("2024-02-04") and end == pd.Timestamp("2024-02-10")
