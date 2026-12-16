"""Tests for explainable anomaly detection using controlled fixtures and the real dataset."""
import datetime as dt

import pandas as pd
import pytest

from app.analytics import anomalies
from app.config import settings
from app.data import database


def make_ticket(ticket_id, created_at, priority="Low", status="Open", resolution=None, response=1.0, rating=None):
    return {
        "ticket_id": ticket_id,
        "created_at": pd.Timestamp(created_at),
        "category": "General",
        "priority": priority,
        "status": status,
        "response_time_hrs": response,
        "resolution_time_hrs": resolution,
        "agent_id": "AGT-01",
        "customer_rating": rating,
        "issue_summary": "test",
    }


def test_iqr_resolution_time_threshold_and_flags():
    # Resolved resolution values sorted: 5,6,7,8,9,10,11,12,30 -> Q1=7, Q3=11, IQR=4, upper=17, extreme=23
    rows = [make_ticket(f"R-{i}", "2024-01-01", status="Resolved", resolution=v, rating=4.0)
            for i, v in enumerate([5, 6, 7, 8, 9, 10, 11, 12, 30])]
    # Unresolved ticket with a large value must be excluded from the calculation and flags
    rows.append(make_ticket("U-1", "2024-01-01", status="Open", resolution=500, priority="Low"))
    df = pd.DataFrame(rows)

    flagged, info = anomalies.detect_resolution_time_anomalies(df)
    assert info["stats"]["q1"] == pytest.approx(7.0)
    assert info["stats"]["q3"] == pytest.approx(11.0)
    assert info["stats"]["iqr"] == pytest.approx(4.0)
    assert info["stats"]["upper_threshold"] == pytest.approx(17.0)
    assert info["stats"]["sample_size"] == 9
    assert [a["ticket_id"] for a in flagged] == ["R-8"]
    assert flagged[0]["severity"] == "high"  # 30 > extreme threshold 23
    assert flagged[0]["metric_value"] == 30.0
    assert flagged[0]["threshold"] == 17.0
    assert flagged[0]["recommendation"]


def test_unresolved_high_priority_age_rules():
    as_of = dt.datetime(2024, 1, 10, 0, 0)
    rows = [
        make_ticket("T-1", "2024-01-08 12:00", priority="Critical", status="Open"),        # 36h -> high
        make_ticket("T-2", "2024-01-08 18:00", priority="High", status="Escalated"),       # 30h -> medium
        make_ticket("T-3", "2024-01-01 00:00", priority="High", status="Open"),            # 216h > 48h -> high
        make_ticket("T-4", "2024-01-09 06:00", priority="Critical", status="Open"),        # 18h <= 24h -> not flagged
        make_ticket("T-5", "2024-01-01 00:00", priority="High", status="Resolved", resolution=5.0),  # resolved
        make_ticket("T-6", "2024-01-01 00:00", priority="Low", status="Open"),             # low priority
        make_ticket("T-7", "2024-01-08 23:00", priority="Critical", status="Open"),        # exactly 25h > 24h
    ]
    df = pd.DataFrame(rows)
    flagged, info = anomalies.detect_unresolved_high_priority_anomalies(df, as_of=as_of)
    by_id = {a["ticket_id"]: a for a in flagged}
    assert set(by_id) == {"T-1", "T-2", "T-3", "T-7"}
    assert by_id["T-1"]["severity"] == "high"
    assert by_id["T-2"]["severity"] == "medium"
    assert by_id["T-3"]["severity"] == "high"
    assert by_id["T-7"]["severity"] == "high"
    assert by_id["T-1"]["metric_value"] == pytest.approx(36.0)
    assert info["age_threshold_hrs"] == 24.0
    assert info["as_of"] == "2024-01-10 00:00:00"


def test_unresolved_boundary_exactly_threshold_is_not_flagged():
    as_of = dt.datetime(2024, 1, 2, 0, 0)
    df = pd.DataFrame([make_ticket("T-1", "2024-01-01 00:00", priority="High", status="Open")])  # 24.0h
    flagged, _ = anomalies.detect_unresolved_high_priority_anomalies(df, as_of=as_of)
    assert flagged == []


def test_iqr_response_time_flags_outlier():
    # Response values: 1,1.5,2,2.5,3,3.5,4,4.5,20 -> Q1=2, Q3=4, IQR=2, upper=7, extreme=10
    values = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 20]
    df = pd.DataFrame([make_ticket(f"T-{i}", "2024-01-01", response=v) for i, v in enumerate(values)])
    flagged, info = anomalies.detect_response_time_anomalies(df)
    assert info["stats"]["upper_threshold"] == pytest.approx(7.0)
    assert [a["ticket_id"] for a in flagged] == ["T-8"]
    assert flagged[0]["severity"] == "high"
    assert flagged[0]["anomaly_type"] == "long_response_time"


def test_detect_anomalies_output_shape_and_filters():
    df = pd.DataFrame(
        [
            make_ticket("T-1", "2024-01-01", priority="Critical", status="Open", response=20),  # unresolved + response anomaly
            make_ticket("T-2", "2024-01-01", priority="High", status="Open", response=1),       # unresolved
            make_ticket("T-3", "2024-01-01", status="Resolved", resolution=100, response=1),    # resolution outlier
            make_ticket("T-4", "2024-01-01", status="Resolved", resolution=5, response=1),
            make_ticket("T-5", "2024-01-01", status="Resolved", resolution=6, response=1),
            make_ticket("T-6", "2024-01-01", status="Resolved", resolution=7, response=1),
            make_ticket("T-7", "2024-01-01", status="Resolved", resolution=8, response=1),
            make_ticket("T-8", "2024-01-01", status="Resolved", resolution=9, response=1),
            make_ticket("T-9", "2024-01-01", status="Resolved", resolution=10, response=1),
        ]
    )
    result = anomalies.detect_anomalies(df, as_of=dt.datetime(2024, 1, 10))
    assert result["total_anomalies"] == len(result["anomalies"]) > 0
    assert result["by_severity"].get("high", 0) + result["by_severity"].get("medium", 0) == result["total_anomalies"]
    assert sum(result["by_type"].values()) == result["total_anomalies"]
    required_keys = {"ticket_id", "anomaly_type", "severity", "description", "metric_value", "threshold", "recommendation"}
    assert all(required_keys.issubset(a.keys()) for a in result["anomalies"])
    assert set(result["thresholds"]) == {"long_resolution_time", "unresolved_high_priority", "long_response_time"}

    only_long = anomalies.detect_anomalies(df, as_of=dt.datetime(2024, 1, 10), anomaly_type="long_resolution_time")
    assert only_long["filtered_count"] == len(only_long["anomalies"]) == only_long["by_type"]["long_resolution_time"]
    assert all(a["anomaly_type"] == "long_resolution_time" for a in only_long["anomalies"])

    high_only = anomalies.detect_anomalies(df, as_of=dt.datetime(2024, 1, 10), severity="high")
    assert all(a["severity"] == "high" for a in high_only["anomalies"])
    # Filtering does not change the overall distribution counts
    assert high_only["total_anomalies"] == result["total_anomalies"]


def test_thresholds_are_configurable(monkeypatch):
    values = [5, 6, 7, 8, 9, 10, 11, 12, 30]
    df = pd.DataFrame([make_ticket(f"R-{i}", "2024-01-01", status="Resolved", resolution=v, rating=4.0)
                       for i, v in enumerate(values)])
    default_flagged, _ = anomalies.detect_resolution_time_anomalies(df)
    assert len(default_flagged) == 1

    monkeypatch.setattr(settings, "iqr_multiplier", 10.0)
    loose_flagged, loose_info = anomalies.detect_resolution_time_anomalies(df)
    assert loose_flagged == []
    assert loose_info["stats"]["upper_threshold"] > 30


def test_actual_dataset_anomalies_match_expected_counts(ingested_db):
    df = database.load_tickets_df(ingested_db)
    result = anomalies.detect_anomalies(df, as_of=dt.datetime(2024, 4, 1))
    assert result["total_anomalies"] == 101
    assert result["by_type"] == {
        "long_resolution_time": 21,
        "unresolved_high_priority": 80,
        "long_response_time": 0,
    }
    assert result["by_severity"] == {"high": 91, "medium": 10}

    res_stats = result["thresholds"]["long_resolution_time"]["stats"]
    assert res_stats["q1"] == pytest.approx(6.15)
    assert res_stats["q3"] == pytest.approx(22.95)
    assert res_stats["upper_threshold"] == pytest.approx(48.15)
    assert res_stats["sample_size"] == 327

    # All long-resolution anomalies are resolved tickets above threshold
    long_res = [a for a in result["anomalies"] if a["anomaly_type"] == "long_resolution_time"]
    assert all(a["metric_value"] > 48.15 for a in long_res)
    # Response-time max (5.0h) is below the IQR threshold (7.65h) -> no flags
    resp_stats = result["thresholds"]["long_response_time"]["stats"]
    assert resp_stats["upper_threshold"] == pytest.approx(7.65)
    assert df["response_time_hrs"].max() <= resp_stats["upper_threshold"]


def test_actual_dataset_as_of_controls_unresolved_count(ingested_db):
    df = database.load_tickets_df(ingested_db)
    early = anomalies.detect_anomalies(df, as_of=dt.datetime(2024, 1, 1, 9, 0))
    # No unresolved high-priority ticket is older than 24h at that early reference time
    assert early["by_type"].get("unresolved_high_priority", 0) == 0
    assert early["by_type"]["long_resolution_time"] == 21
