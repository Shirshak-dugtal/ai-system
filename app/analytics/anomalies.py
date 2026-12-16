"""Explainable anomaly detection.

Three methods (all thresholds configurable via settings / env vars):
1. Abnormally long resolution times — IQR on Resolved tickets with resolution_time_hrs.
   upper = Q3 + multiplier * IQR (default multiplier 1.5).
2. Unresolved high-priority tickets — priority High/Critical, status != Resolved,
   age since created_at (as of reference time) > configured hours (default 24).
3. Abnormally long response times — IQR on response_time_hrs, same outlier rule.

Severity: an IQR outlier above Q3 + extreme_multiplier * IQR (default 3.0) is "high",
otherwise "medium". Unresolved critical tickets are "high", unresolved high-priority
tickets are "medium" (or "high" once older than 2x the age threshold).
"""
from datetime import datetime
from typing import Any, Optional

import pandas as pd

from app.config import get_reference_time, settings
from app.data.models import ALLOWED_PRIORITIES


def _fmt(value: Optional[float], digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{round(float(value), digits)} hrs"


def _iqr_threshold(values: pd.Series, multiplier: float) -> Optional[dict[str, float]]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if len(clean) < 4:
        return None
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    return {
        "q1": round(q1, 3),
        "q3": round(q3, 3),
        "iqr": round(iqr, 3),
        "upper_threshold": round(q3 + multiplier * iqr, 3),
        "extreme_threshold": round(q3 + settings.iqr_extreme_multiplier * iqr, 3),
        "sample_size": int(len(clean)),
    }


def _severity_for_iqr(value: float, stats: dict[str, float]) -> str:
    return "high" if value > stats["extreme_threshold"] else "medium"


def detect_resolution_time_anomalies(df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resolved = df[(df["status"] == "Resolved") & df["resolution_time_hrs"].notna()]
    stats = _iqr_threshold(resolved["resolution_time_hrs"], settings.iqr_multiplier)
    info: dict[str, Any] = {"method": "IQR", "multiplier": settings.iqr_multiplier, "stats": stats}
    if stats is None:
        return [], info
    threshold = stats["upper_threshold"]
    flagged = resolved[resolved["resolution_time_hrs"] > threshold]
    anomalies: list[dict[str, Any]] = []
    for _, row in flagged.sort_values("resolution_time_hrs", ascending=False).iterrows():
        value = float(row["resolution_time_hrs"])
        anomalies.append(
            {
                "ticket_id": str(row["ticket_id"]),
                "anomaly_type": "long_resolution_time",
                "severity": _severity_for_iqr(value, stats),
                "description": (
                    f"Resolution time of {_fmt(value)} exceeds the IQR upper threshold of {_fmt(threshold)} "
                    f"(Q3={_fmt(stats['q3'])}, IQR={_fmt(stats['iqr'])}, multiplier={settings.iqr_multiplier})."
                ),
                "metric_name": "resolution_time_hrs",
                "metric_value": round(value, 3),
                "threshold": threshold,
                "recommendation": "Review the ticket for process bottlenecks and confirm whether the long resolution time was justified.",
                "category": row.get("category"),
                "priority": row.get("priority"),
                "agent_id": row.get("agent_id"),
            }
        )
    return anomalies, info


def detect_unresolved_high_priority_anomalies(
    df: pd.DataFrame, as_of: Optional[datetime] = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reference = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(get_reference_time())
    age_threshold = settings.unresolved_high_priority_age_hrs
    info: dict[str, Any] = {
        "method": "age_threshold",
        "as_of": reference.isoformat(sep=" ", timespec="seconds"),
        "age_threshold_hrs": age_threshold,
        "priorities": ["High", "Critical"],
        "status_condition": "status != Resolved",
    }
    if df.empty:
        return [], info
    work = df.copy()
    work["created_at"] = pd.to_datetime(work["created_at"], errors="coerce")
    mask = (
        work["priority"].isin(["High", "Critical"])
        & (work["status"] != "Resolved")
        & work["created_at"].notna()
    )
    candidates = work[mask].copy()
    candidates["age_hrs"] = (reference - candidates["created_at"]).dt.total_seconds() / 3600.0
    flagged = candidates[candidates["age_hrs"] > age_threshold]
    anomalies: list[dict[str, Any]] = []
    for _, row in flagged.sort_values("age_hrs", ascending=False).iterrows():
        age = float(row["age_hrs"])
        if row["priority"] == "Critical" or age > 2 * age_threshold:
            severity = "high"
        else:
            severity = "medium"
        anomalies.append(
            {
                "ticket_id": str(row["ticket_id"]),
                "anomaly_type": "unresolved_high_priority",
                "severity": severity,
                "description": (
                    f"{row['priority']}-priority ticket is still '{row['status']}' after {age:.1f} hours "
                    f"(threshold: {age_threshold:g} hours as of {reference.strftime('%Y-%m-%d %H:%M')})."
                ),
                "metric_name": "ticket_age_hrs",
                "metric_value": round(age, 2),
                "threshold": age_threshold,
                "recommendation": "Escalate to the assigned agent or a team lead and provide a status update to the customer.",
                "category": row.get("category"),
                "priority": row.get("priority"),
                "agent_id": row.get("agent_id"),
            }
        )
    return anomalies, info


def detect_response_time_anomalies(df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats = _iqr_threshold(df["response_time_hrs"], settings.iqr_multiplier)
    info: dict[str, Any] = {"method": "IQR", "multiplier": settings.iqr_multiplier, "stats": stats}
    if stats is None:
        return [], info
    threshold = stats["upper_threshold"]
    flagged = df[df["response_time_hrs"] > threshold]
    anomalies: list[dict[str, Any]] = []
    for _, row in flagged.sort_values("response_time_hrs", ascending=False).iterrows():
        value = float(row["response_time_hrs"])
        anomalies.append(
            {
                "ticket_id": str(row["ticket_id"]),
                "anomaly_type": "long_response_time",
                "severity": _severity_for_iqr(value, stats),
                "description": (
                    f"First response time of {_fmt(value)} exceeds the IQR upper threshold of {_fmt(threshold)} "
                    f"(Q3={_fmt(stats['q3'])}, IQR={_fmt(stats['iqr'])}, multiplier={settings.iqr_multiplier})."
                ),
                "metric_name": "response_time_hrs",
                "metric_value": round(value, 3),
                "threshold": threshold,
                "recommendation": "Check first-response staffing and alerting for the relevant queue.",
                "category": row.get("category"),
                "priority": row.get("priority"),
                "agent_id": row.get("agent_id"),
            }
        )
    return anomalies, info


def detect_anomalies(
    df: pd.DataFrame,
    as_of: Optional[datetime] = None,
    severity: Optional[str] = None,
    anomaly_type: Optional[str] = None,
) -> dict[str, Any]:
    """Run all anomaly detectors and return counts, distributions and detail rows."""
    resolution_anomalies, resolution_info = detect_resolution_time_anomalies(df)
    unresolved_anomalies, unresolved_info = detect_unresolved_high_priority_anomalies(df, as_of=as_of)
    response_anomalies, response_info = detect_response_time_anomalies(df)

    all_anomalies = resolution_anomalies + unresolved_anomalies + response_anomalies
    # Distribution summaries reflect all detected anomalies before optional API filters.
    # All categories are always present (zero counts included) for stable API responses.
    by_severity: dict[str, int] = {"high": 0, "medium": 0}
    by_type: dict[str, int] = {
        "long_resolution_time": 0,
        "unresolved_high_priority": 0,
        "long_response_time": 0,
    }
    for item in all_anomalies:
        by_severity[item["severity"]] = by_severity.get(item["severity"], 0) + 1
        by_type[item["anomaly_type"]] = by_type.get(item["anomaly_type"], 0) + 1

    filtered = all_anomalies
    if severity:
        filtered = [a for a in filtered if a["severity"] == severity.lower()]
    if anomaly_type:
        filtered = [a for a in filtered if a["anomaly_type"] == anomaly_type]

    filtered.sort(key=lambda a: (a["anomaly_type"], -a["metric_value"]))
    return {
        "total_anomalies": len(all_anomalies),
        "filtered_count": len(filtered),
        "by_severity": by_severity,
        "by_type": by_type,
        "anomalies": filtered,
        "thresholds": {
            "long_resolution_time": resolution_info,
            "unresolved_high_priority": unresolved_info,
            "long_response_time": response_info,
        },
    }
