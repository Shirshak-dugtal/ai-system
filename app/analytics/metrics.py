"""Reusable analytics functions computed with Pandas over SQLite-derived data.

Null handling rules:
- Average customer rating uses only non-null ratings.
- Average resolution time uses only Resolved tickets with a non-null resolution_time_hrs.
- Unresolved tickets are never treated as having 0 resolution time.
"""
from typing import Any, Optional

import pandas as pd

from app.data.models import CATEGORICAL_FIELDS


def _round(value: Any, digits: int = 2) -> Optional[float]:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def total_tickets(df: pd.DataFrame) -> int:
    return int(len(df))


def count_by_status(df: pd.DataFrame, status: str) -> int:
    return int((df["status"] == status).sum())


def count_by_priority(df: pd.DataFrame, priority: str) -> int:
    return int((df["priority"] == priority).sum())


def open_tickets(df: pd.DataFrame) -> int:
    return count_by_status(df, "Open")


def resolved_tickets(df: pd.DataFrame) -> int:
    return count_by_status(df, "Resolved")


def escalated_tickets(df: pd.DataFrame) -> int:
    return count_by_status(df, "Escalated")


def critical_tickets(df: pd.DataFrame) -> int:
    return count_by_priority(df, "Critical")


def unresolved_tickets(df: pd.DataFrame) -> int:
    return int((df["status"] != "Resolved").sum())


def average_response_time(df: pd.DataFrame) -> Optional[float]:
    values = pd.to_numeric(df["response_time_hrs"], errors="coerce").dropna()
    return _round(values.mean()) if len(values) else None


def average_resolution_time(df: pd.DataFrame) -> Optional[float]:
    """Average resolution time over Resolved tickets with a valid resolution time."""
    mask = (df["status"] == "Resolved") & df["resolution_time_hrs"].notna()
    values = pd.to_numeric(df.loc[mask, "resolution_time_hrs"], errors="coerce").dropna()
    return _round(values.mean()) if len(values) else None


def average_customer_rating(df: pd.DataFrame) -> Optional[float]:
    values = pd.to_numeric(df["customer_rating"], errors="coerce").dropna()
    return _round(values.mean()) if len(values) else None


def group_count(df: pd.DataFrame, column: str) -> list[dict[str, Any]]:
    """Counts per category/priority/status/agent, sorted by count descending."""
    if column not in df.columns:
        return []
    counts = df[column].fillna("Unknown").value_counts()
    return [{column: str(k), "ticket_count": int(v)} for k, v in counts.items()]


def tickets_by_category(df: pd.DataFrame) -> list[dict[str, Any]]:
    return group_count(df, "category")


def tickets_by_priority(df: pd.DataFrame) -> list[dict[str, Any]]:
    return group_count(df, "priority")


def tickets_by_status(df: pd.DataFrame) -> list[dict[str, Any]]:
    return group_count(df, "status")


def tickets_by_agent(df: pd.DataFrame) -> list[dict[str, Any]]:
    return group_count(df, "agent_id")


def agent_performance(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Per-agent metrics: tickets, resolved, open, escalated, avg times, avg rating."""
    rows: list[dict[str, Any]] = []
    for agent, group in df.groupby("agent_id", dropna=False):
        resolved_mask = group["status"] == "Resolved"
        res_values = pd.to_numeric(group.loc[resolved_mask, "resolution_time_hrs"], errors="coerce").dropna()
        rating_values = pd.to_numeric(group["customer_rating"], errors="coerce").dropna()
        response_values = pd.to_numeric(group["response_time_hrs"], errors="coerce").dropna()
        rows.append(
            {
                "agent_id": str(agent) if pd.notna(agent) else "Unknown",
                "ticket_count": int(len(group)),
                "resolved_tickets": int(resolved_mask.sum()),
                "open_tickets": int((group["status"] == "Open").sum()),
                "escalated_tickets": int((group["status"] == "Escalated").sum()),
                "average_response_time_hrs": _round(response_values.mean()) if len(response_values) else None,
                "average_resolution_time_hrs": _round(res_values.mean()) if len(res_values) else None,
                "average_customer_rating": _round(rating_values.mean()) if len(rating_values) else None,
                "rated_tickets": int(len(rating_values)),
            }
        )
    rows.sort(key=lambda r: (-r["ticket_count"], r["agent_id"]))
    return rows


def lowest_rated_agents(df: pd.DataFrame) -> list[dict[str, Any]]:
    rows = [r for r in agent_performance(df) if r["average_customer_rating"] is not None]
    rows.sort(key=lambda r: (r["average_customer_rating"], r["agent_id"]))
    return rows


def highest_rated_agents(df: pd.DataFrame) -> list[dict[str, Any]]:
    rows = [r for r in agent_performance(df) if r["average_customer_rating"] is not None]
    rows.sort(key=lambda r: (-r["average_customer_rating"], r["agent_id"]))
    return rows


def top_performing_agents(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Rank agents by resolved ticket count, then average rating."""
    rows = agent_performance(df)
    rows.sort(
        key=lambda r: (
            -r["resolved_tickets"],
            -(r["average_customer_rating"] or 0),
            r["agent_id"],
        )
    )
    return rows


def resolution_time_by_category(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Average/median/min/max resolution time per category over Resolved tickets only."""
    rows: list[dict[str, Any]] = []
    resolved = df[df["status"] == "Resolved"]
    for category, group in resolved.groupby("category", dropna=False):
        values = pd.to_numeric(group["resolution_time_hrs"], errors="coerce").dropna()
        rows.append(
            {
                "category": str(category),
                "resolved_tickets": int(len(values)),
                "average_resolution_time_hrs": _round(values.mean()) if len(values) else None,
                "median_resolution_time_hrs": _round(values.median()) if len(values) else None,
                "min_resolution_time_hrs": _round(values.min()) if len(values) else None,
                "max_resolution_time_hrs": _round(values.max()) if len(values) else None,
            }
        )
    rows.sort(key=lambda r: -(r["average_resolution_time_hrs"] or 0))
    return rows


def monthly_distribution(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Ticket counts per calendar month based on created_at."""
    if df.empty:
        return []
    work = df.copy()
    work["created_at"] = pd.to_datetime(work["created_at"], errors="coerce")
    work = work.dropna(subset=["created_at"])
    work["month"] = work["created_at"].dt.strftime("%Y-%m")
    counts = work["month"].value_counts().sort_index()
    return [{"month": str(k), "ticket_count": int(v)} for k, v in counts.items()]


def summary_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """All overview dashboard metrics in one dict."""
    resolved = resolved_tickets(df)
    total = total_tickets(df)
    return {
        "total_tickets": total,
        "open_tickets": open_tickets(df),
        "resolved_tickets": resolved,
        "escalated_tickets": escalated_tickets(df),
        "unresolved_tickets": unresolved_tickets(df),
        "critical_tickets": critical_tickets(df),
        "resolution_rate_pct": _round((resolved / total) * 100) if total else None,
        "average_response_time_hrs": average_response_time(df),
        "average_resolution_time_hrs": average_resolution_time(df),
        "average_customer_rating": average_customer_rating(df),
        "rated_tickets": int(pd.to_numeric(df["customer_rating"], errors="coerce").notna().sum()) if len(df) else 0,
        "date_range": {
            "min": df["created_at"].min().isoformat(sep=" ") if len(df) and pd.notna(df["created_at"].min()) else None,
            "max": df["created_at"].max().isoformat(sep=" ") if len(df) and pd.notna(df["created_at"].max()) else None,
        },
    }


def full_analytics(df: pd.DataFrame) -> dict[str, Any]:
    """Summary plus breakdowns used by the API and dashboard."""
    return {
        "summary": summary_metrics(df),
        "tickets_by_category": tickets_by_category(df),
        "tickets_by_priority": tickets_by_priority(df),
        "tickets_by_status": tickets_by_status(df),
        "tickets_by_agent": tickets_by_agent(df),
        "agent_performance": agent_performance(df),
        "lowest_rated_agents": lowest_rated_agents(df),
        "highest_rated_agents": highest_rated_agents(df),
        "top_performing_agents": top_performing_agents(df),
        "resolution_time_by_category": resolution_time_by_category(df),
        "monthly_distribution": monthly_distribution(df),
    }
