"""Deterministic query execution with Pandas. No SQL/code from the LLM is ever run."""
from datetime import datetime, timedelta
from typing import Any, Optional

import pandas as pd

from app.config import get_reference_time
from app.core.query_parser import QueryFilter, QueryIntent
from app.data.models import CATEGORICAL_FIELDS, METRIC_TO_FIELD, NUMERIC_FIELDS

METRIC_LABELS = {
    "ticket_count": "ticket count",
    "average_response_time_hrs": "average response time (hours)",
    "average_resolution_time_hrs": "average resolution time (hours)",
    "average_customer_rating": "average customer rating",
    "sum_response_time_hrs": "total response time (hours)",
    "sum_resolution_time_hrs": "total resolution time (hours)",
    "sum_customer_rating": "total customer rating",
    "min_response_time_hrs": "minimum response time (hours)",
    "min_resolution_time_hrs": "minimum resolution time (hours)",
    "min_customer_rating": "minimum customer rating",
    "max_response_time_hrs": "maximum response time (hours)",
    "max_resolution_time_hrs": "maximum resolution time (hours)",
    "max_customer_rating": "maximum customer rating",
}

DEFAULT_LIST_LIMIT = 100

_CATEGORICAL_LOOKUP = {"category", "priority", "status"}


class QueryExecutionError(Exception):
    """Raised when an intent cannot be executed against the data."""


def _clean_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        return value.isoformat(sep=" ")
    if isinstance(value, float):
        return round(value, 4)
    if hasattr(value, "item"):
        return value.item()
    return value


def _record_to_dict(row: pd.Series, columns: list[str]) -> dict[str, Any]:
    return {col: _clean_value(row[col]) for col in columns}


def _month_bounds(year: int, month: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(year=year, month=month, day=1)
    if month == 12:
        next_start = pd.Timestamp(year=year + 1, month=1, day=1)
    else:
        next_start = pd.Timestamp(year=year, month=month + 1, day=1)
    return start, next_start - pd.Timedelta(seconds=1)


def resolve_date_preset(
    preset: str,
    reference_time: Optional[datetime] = None,
    dataset_min: Optional[pd.Timestamp] = None,
    dataset_max: Optional[pd.Timestamp] = None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Convert a named date preset into an inclusive (start, end) timestamp window."""
    ref = pd.Timestamp(reference_time) if reference_time is not None else pd.Timestamp(get_reference_time())
    preset = preset.lower()
    day_start = ref.normalize()
    day_end = day_start + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    if preset == "today":
        return day_start, day_end
    if preset == "yesterday":
        return day_start - pd.Timedelta(days=1), day_start - pd.Timedelta(seconds=1)
    if preset == "this_week":
        start = day_start - pd.Timedelta(days=ref.weekday())
        return start, start + pd.Timedelta(days=7) - pd.Timedelta(seconds=1)
    if preset == "last_week":
        start = day_start - pd.Timedelta(days=ref.weekday() + 7)
        return start, start + pd.Timedelta(days=7) - pd.Timedelta(seconds=1)
    if preset == "this_month":
        return _month_bounds(ref.year, ref.month)
    if preset == "last_month":
        first_this = ref.replace(day=1)
        prev = first_this - pd.Timedelta(days=1)
        return _month_bounds(prev.year, prev.month)
    if preset == "last_7_days":
        return day_start - pd.Timedelta(days=6), day_end
    if preset == "last_30_days":
        return day_start - pd.Timedelta(days=29), day_end
    if preset == "latest_week":
        if dataset_max is None or pd.isna(dataset_max):
            raise QueryExecutionError("Cannot determine latest_week: dataset has no created_at values")
        end = pd.Timestamp(dataset_max)
        start = end.normalize() - pd.Timedelta(days=6)
        return start, end
    if preset == "latest_month":
        if dataset_max is None or pd.isna(dataset_max):
            raise QueryExecutionError("Cannot determine latest_month: dataset has no created_at values")
        end_max = pd.Timestamp(dataset_max)
        return _month_bounds(end_max.year, end_max.month)
    raise QueryExecutionError(f"Unsupported date preset: {preset}")


def _normalize_categorical(field: str, value: Any) -> Any:
    if value is None:
        return None
    text = str(value).strip()
    if field in _CATEGORICAL_LOOKUP:
        return text.title()
    if field == "agent_id":
        return text.upper()
    return text


def _series_text(series: pd.Series, field: str) -> pd.Series:
    text = series.astype("string").str.strip()
    if field in _CATEGORICAL_LOOKUP:
        return text.str.lower()
    if field == "agent_id":
        return text.str.upper()
    return text.str.lower()


def _to_number(value: Any, field: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise QueryExecutionError(f"Value {value!r} is not numeric for field '{field}'") from exc


def _to_timestamp(value: Any, field: str) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(value)
    except Exception as exc:
        raise QueryExecutionError(f"Value {value!r} is not a valid date/time for '{field}'") from exc
    if pd.isna(ts):
        raise QueryExecutionError(f"Value {value!r} is not a valid date/time for '{field}'")
    return ts


def _apply_single_filter(
    df: pd.DataFrame,
    flt: QueryFilter,
    reference_time: Optional[datetime],
    dataset_min: Optional[pd.Timestamp],
    dataset_max: Optional[pd.Timestamp],
) -> pd.DataFrame:
    field, op, value = flt.field, flt.operator, flt.value
    if field not in df.columns:
        raise QueryExecutionError(f"Field '{field}' is not available in the dataset")
    series = df[field]

    if op == "not_null":
        return df[series.notna()]
    if op == "is_null":
        return df[series.isna()]

    if field == "created_at":
        created = pd.to_datetime(series, errors="coerce")
        if op == "date_range":
            start, end = resolve_date_preset(str(value), reference_time, dataset_min, dataset_max)
            return df[(created >= start) & (created <= end)]
        if op == "between":
            start = _to_timestamp(value[0], field).normalize()
            end_raw = _to_timestamp(value[1], field)
            end = end_raw + pd.Timedelta(days=1) - pd.Timedelta(seconds=1) if end_raw == end_raw.normalize() else end_raw
            return df[(created >= start) & (created <= end)]
        if op == "eq":
            ts = _to_timestamp(value, field)
            if ts == ts.normalize():
                return df[created.dt.normalize() == ts]
            return df[created == ts]
        if op == "neq":
            ts = _to_timestamp(value, field)
            if ts == ts.normalize():
                return df[created.dt.normalize() != ts]
            return df[created != ts]
        ts = _to_timestamp(value, field)
        if op == "gt":
            return df[created > ts]
        if op == "gte":
            return df[created >= ts]
        if op == "lt":
            return df[created < ts]
        if op == "lte":
            return df[created <= ts]
        raise QueryExecutionError(f"Operator '{op}' is not supported for created_at")

    if field in NUMERIC_FIELDS:
        numeric = pd.to_numeric(series, errors="coerce")
        if op in ("eq", "neq", "gt", "gte", "lt", "lte"):
            number = _to_number(value, field)
            if op == "eq":
                return df[numeric == number]
            if op == "neq":
                return df[numeric != number]
            if op == "gt":
                return df[numeric > number]
            if op == "gte":
                return df[numeric >= number]
            if op == "lt":
                return df[numeric < number]
            return df[numeric <= number]
        if op == "between":
            low, high = _to_number(value[0], field), _to_number(value[1], field)
            return df[(numeric >= low) & (numeric <= high)]
        if op in ("in", "not_in"):
            numbers = [_to_number(v, field) for v in value]
            return df[numeric.isin(numbers)] if op == "in" else df[~numeric.isin(numbers)]
        if op == "contains":
            return df[numeric.astype("string").str.contains(str(value), case=False, na=False)]
        raise QueryExecutionError(f"Operator '{op}' is not supported for numeric field '{field}'")

    # Text/categorical fields
    text = _series_text(series, field)
    if op in ("eq", "neq"):
        target = str(_normalize_categorical(field, value)).strip().lower()
        mask = text == target
        return df[mask] if op == "eq" else df[~mask & series.notna()]
    if op == "contains":
        return df[text.str.contains(str(value).strip().lower(), regex=False, na=False)]
    if op in ("in", "not_in"):
        targets = [str(_normalize_categorical(field, v)).strip().lower() for v in value]
        mask = text.isin(targets)
        return df[mask] if op == "in" else df[~mask & series.notna()]
    if op in ("gt", "gte", "lt", "lte"):
        target = str(value).strip().lower()
        if op == "gt":
            return df[text > target]
        if op == "gte":
            return df[text >= target]
        if op == "lt":
            return df[text < target]
        return df[text <= target]
    raise QueryExecutionError(f"Operator '{op}' is not supported for field '{field}'")


def describe_filter(flt: QueryFilter, reference_time: Optional[datetime] = None,
                    dataset_min: Optional[pd.Timestamp] = None,
                    dataset_max: Optional[pd.Timestamp] = None) -> str:
    if flt.operator in ("not_null", "is_null"):
        return f"{flt.field} {'is not null' if flt.operator == 'not_null' else 'is null'}"
    if flt.operator == "date_range":
        start, end = resolve_date_preset(str(flt.value), reference_time, dataset_min, dataset_max)
        return f"created_at {flt.value} ({start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')})"
    if flt.operator == "between":
        return f"{flt.field} between {flt.value[0]} and {flt.value[1]}"
    if flt.operator in ("in", "not_in"):
        return f"{flt.field} {'in' if flt.operator == 'in' else 'not in'} {', '.join(str(v) for v in flt.value)}"
    symbol = {
        "eq": "=", "neq": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "contains": "contains",
    }.get(flt.operator, flt.operator)
    return f"{flt.field} {symbol} {flt.value}"


def apply_filters(
    df: pd.DataFrame,
    filters: list[QueryFilter],
    reference_time: Optional[datetime] = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Apply validated filters sequentially and return (filtered_df, descriptions, notes)."""
    work = df.copy()
    if "created_at" in work.columns:
        work["created_at"] = pd.to_datetime(work["created_at"], errors="coerce")
    dataset_min = work["created_at"].min() if len(work) else None
    dataset_max = work["created_at"].max() if len(work) else None

    descriptions: list[str] = []
    notes: list[str] = []
    for flt in filters:
        work = _apply_single_filter(work, flt, reference_time, dataset_min, dataset_max)
        descriptions.append(describe_filter(flt, reference_time, dataset_min, dataset_max))

    for flt in filters:
        if flt.field == "created_at" and flt.operator == "date_range":
            preset = str(flt.value).lower()
            if preset in ("today", "yesterday", "this_week", "last_week", "this_month", "last_month", "last_7_days", "last_30_days"):
                start, end = resolve_date_preset(preset, reference_time, dataset_min, dataset_max)
                ref_text = (reference_time or get_reference_time()).strftime("%Y-%m-%d %H:%M")
                range_text = ""
                if dataset_min is not None and dataset_max is not None:
                    range_text = (
                        f" The dataset contains tickets created from {dataset_min.strftime('%Y-%m-%d')} "
                        f"to {dataset_max.strftime('%Y-%m-%d')}."
                    )
                note = (
                    f"Relative period '{preset}' was evaluated against the reference time {ref_text} "
                    f"as {start.strftime('%Y-%m-%d %H:%M')} to {end.strftime('%Y-%m-%d %H:%M')}.{range_text}"
                )
                if len(work) == 0:
                    note += (
                        " No tickets fall in that window, so the empty result is real — not an error. "
                        "Try an explicit date range or a 'latest week' / 'latest month' question."
                    )
                notes.append(note)
            elif preset in ("latest_week", "latest_month"):
                start, end = resolve_date_preset(preset, reference_time, dataset_min, dataset_max)
                notes.append(
                    f"'{preset}' was evaluated against the dataset's latest available date as "
                    f"{start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}."
                )
    return work, descriptions, notes


def compute_metric(group: pd.DataFrame, metric: str) -> tuple[Optional[float], int]:
    """Compute an allowlisted metric. Returns (value, considered_count)."""
    if metric == "ticket_count":
        return float(len(group)), int(len(group))
    if metric not in METRIC_TO_FIELD:
        raise QueryExecutionError(f"Unsupported metric: {metric}")
    field, agg = METRIC_TO_FIELD[metric]
    work = group
    note_mask = work[field].notna()
    if field == "resolution_time_hrs":
        # Resolution-time metrics only consider Resolved tickets with a recorded resolution time.
        note_mask = note_mask & (work["status"] == "Resolved")
    values = pd.to_numeric(work.loc[note_mask, field], errors="coerce").dropna()
    considered = int(len(values))
    if considered == 0:
        return None, 0
    if agg == "mean":
        result = float(values.mean())
    elif agg == "sum":
        result = float(values.sum())
    elif agg == "min":
        result = float(values.min())
    elif agg == "max":
        result = float(values.max())
    else:  # pragma: no cover
        raise QueryExecutionError(f"Unsupported aggregation: {agg}")
    return round(result, 4), considered


def _passes_having(value: float, operator: str, threshold: float) -> bool:
    if operator == "gt":
        return value > threshold
    if operator == "gte":
        return value >= threshold
    if operator == "lt":
        return value < threshold
    if operator == "lte":
        return value <= threshold
    if operator == "eq":
        return value == threshold
    if operator == "neq":
        return value != threshold
    raise QueryExecutionError(f"Unsupported having operator: {operator}")


def execute_intent(
    intent: QueryIntent,
    df: pd.DataFrame,
    reference_time: Optional[datetime] = None,
) -> dict[str, Any]:
    """Execute a validated intent against the tickets DataFrame."""
    work = df.copy()
    if "created_at" in work.columns:
        work["created_at"] = pd.to_datetime(work["created_at"], errors="coerce")

    filtered, filter_descriptions, notes = apply_filters(work, intent.filters, reference_time)
    result: dict[str, Any] = {
        "operation": intent.operation,
        "metric": intent.metric,
        "group_by": intent.group_by,
        "applied_filters": filter_descriptions,
        "notes": notes,
        "matched_tickets": int(len(filtered)),
        "rows": [],
        "value": None,
        "tickets_considered": 0,
        "truncated": False,
    }

    if intent.operation == "count":
        result["value"] = int(len(filtered))
        result["tickets_considered"] = int(len(filtered))
        result["rows"] = [{"ticket_count": int(len(filtered))}]
        return result

    if intent.operation == "list":
        columns = [c for c in df.columns]
        if intent.sort_by and intent.sort_by not in ("metric", "ticket_count") and intent.sort_by in filtered.columns:
            ascending = intent.sort_order != "descending"
            filtered = filtered.sort_values(intent.sort_by, ascending=ascending, kind="mergesort", na_position="last")
        else:
            filtered = filtered.sort_values("ticket_id", ascending=True, kind="mergesort")

        limit = intent.limit if intent.limit is not None else DEFAULT_LIST_LIMIT
        if len(filtered) > limit:
            result["truncated"] = True
            notes.append(f"Showing the first {limit} of {len(filtered)} matching tickets (limit applied).")
        limited = filtered.head(limit)
        result["rows"] = [_record_to_dict(row, columns) for _, row in limited.iterrows()]
        result["tickets_considered"] = int(len(limited))
        result["limit"] = limit
        return result

    # operation == aggregate
    metric = intent.metric or "ticket_count"
    result["metric"] = metric

    if intent.group_by is None:
        value, considered = compute_metric(filtered, metric)
        result["value"] = None if value is None else round(value, 4)
        result["tickets_considered"] = considered
        if value is not None:
            result["rows"] = [
                {"metric": metric, "value": round(value, 4), "tickets_considered": considered}
            ]
        return result

    group_field = intent.group_by
    rows: list[dict[str, Any]] = []
    for key, group in filtered.groupby(group_field, dropna=True):
        value, considered = compute_metric(group, metric)
        if value is None:
            continue
        rows.append(
            {
                "group": str(key),
                "metric": metric,
                "value": round(value, 4),
                "tickets_considered": considered,
            }
        )

    if intent.having is not None:
        rows = [
            r
            for r in rows
            if _passes_having(float(r["value"]), intent.having.operator, float(intent.having.value))
        ]

    sort_by = intent.sort_by or "metric"
    if sort_by in (None, "metric", "ticket_count", metric):
        rows.sort(key=lambda r: r["value"], reverse=(intent.sort_order != "ascending"))
    elif sort_by == group_field:
        rows.sort(key=lambda r: r["group"], reverse=(intent.sort_order == "descending"))
    else:
        rows.sort(key=lambda r: r["value"], reverse=(intent.sort_order != "ascending"))

    if intent.limit is not None and len(rows) > intent.limit:
        rows = rows[: intent.limit]

    result["rows"] = rows
    result["tickets_considered"] = int(len(filtered))
    if rows:
        result["value"] = rows[0]["value"]
    return result


def _display_number(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number == int(number):
        return str(int(number))
    return str(round(number, 2))


def format_answer(intent: QueryIntent, result: dict[str, Any]) -> str:
    """Build a human-readable answer strictly from computed execution results."""
    metric = result.get("metric") or "ticket_count"
    label = METRIC_LABELS.get(metric, metric)
    filters = result.get("applied_filters") or []
    criteria = f" matching {', '.join(filters)}" if filters else ""

    if intent.operation == "count":
        n = result["value"]
        if n == 0:
            return f"There are no tickets{criteria}."
        return f"There are {n} ticket{'s' if n != 1 else ''}{criteria}."

    if intent.operation == "list":
        rows = result["rows"]
        total = result["matched_tickets"]
        if total == 0:
            return f"No tickets found{criteria}."
        shown = len(rows)
        if result.get("truncated"):
            return f"Found {total} tickets{criteria}; showing the first {shown} in the table."
        return f"Found {total} ticket{'s' if total != 1 else ''}{criteria}. Details are in the table."

    if intent.group_by is None:
        value = result.get("value")
        if value is None:
            if result["matched_tickets"] == 0:
                return f"No tickets found{criteria}, so {label} cannot be calculated."
            return (
                f"No valid values are available to calculate {label}{criteria} "
                f"(for resolution time, only Resolved tickets with a recorded resolution time count)."
            )
        if metric == "ticket_count":
            return f"There are {int(value)} tickets{criteria}."
        considered = result.get("tickets_considered", 0)
        unit = " hour" if metric.endswith("_time_hrs") and not metric.startswith("sum_") else ""
        if metric.startswith("average_") and unit:
            unit = " hours"
        if metric.startswith("sum_") and unit:
            unit = " hours"
        display = _display_number(value)
        return (
            f"The {label}{criteria} is {display}{unit}, based on {considered} ticket"
            f"{'s' if considered != 1 else ''} with a recorded value."
        )

    rows = result["rows"]
    if not rows:
        if intent.having is not None:
            op_text = {
                "gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "eq": "=", "neq": "!=",
            }.get(intent.having.operator, intent.having.operator)
            return (
                f"No {intent.group_by} group has {label} {op_text} {intent.having.value:g}{criteria}."
            )
        if result["matched_tickets"] == 0:
            return (
                f"No tickets match the requested criteria{criteria}, so {label} by {intent.group_by} "
                "cannot be calculated."
            )
        return f"No data is available to calculate {label} by {intent.group_by}{criteria}."
    order_word = "lowest" if intent.sort_order == "ascending" else "highest"
    top = rows[0]
    if metric == "ticket_count":
        answer = (
            f"{intent.group_by} {top['group']} has the {order_word} ticket count: "
            f"{int(top['value'])} tickets{criteria}."
        )
    else:
        answer = (
            f"{intent.group_by} {top['group']} has the {order_word} {label}: "
            f"{_display_number(top['value'])}{criteria}."
        )
    if len(rows) > 1:
        answer += f" {len(rows)} group{'s' if len(rows) != 1 else ''} returned; full breakdown is in the table."
    return answer
