"""Natural language -> validated structured query intent.

The LLM only translates the question into a JSON intent. Pydantic validates it
against strict allowlists; the LLM never computes results or writes SQL/code.
"""
import logging
import re
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.config import get_reference_time
from app.core.llm import LLMError, get_llm_client
from app.data.models import (
    ALLOWED_FIELDS,
    ALLOWED_GROUP_FIELDS,
    ALLOWED_METRICS,
    ALLOWED_OPERATORS,
    DATE_PRESETS,
    METRIC_TO_FIELD,
)

logger = logging.getLogger(__name__)


class QueryParseError(Exception):
    """Raised when the question cannot be turned into a valid query intent."""


OPERATION_ALIASES = {
    "count": "count",
    "count_tickets": "count",
    "list": "list",
    "filter": "list",
    "show": "list",
    "list_tickets": "list",
    "find": "list",
    "aggregate": "aggregate",
    "average": "aggregate",
    "avg": "aggregate",
    "mean": "aggregate",
    "sum": "aggregate",
    "min": "aggregate",
    "minimum": "aggregate",
    "max": "aggregate",
    "maximum": "aggregate",
    "group_by": "aggregate",
    "grouped_aggregation": "aggregate",
    "group": "aggregate",
    "top_n": "aggregate",
    "bottom_n": "aggregate",
    "top": "aggregate",
    "bottom": "aggregate",
}

OPERATOR_ALIASES = {
    "=": "eq",
    "==": "eq",
    "equals": "eq",
    "!=": "neq",
    "<>": "neq",
    "not_equals": "neq",
    "not_equal": "neq",
    ">": "gt",
    "greater_than": "gt",
    ">=": "gte",
    "ge": "gte",
    "greater_than_or_equal": "gte",
    "<": "lt",
    "less_than": "lt",
    "<=": "lte",
    "le": "lte",
    "less_than_or_equal": "lte",
    "not_null": "not_null",
    "not null": "not_null",
    "is_not_null": "not_null",
    "is_not_null_value": "not_null",
    "not_empty": "not_null",
    "is_null": "is_null",
    "is null": "is_null",
    "null": "is_null",
    "empty": "is_null",
    "between": "between",
    "date_between": "between",
    "date_range": "date_range",
    "relative": "date_range",
    "relative_date": "date_range",
    "preset": "date_range",
    "contains": "contains",
    "like": "contains",
    "in": "in",
    "not_in": "not_in",
}

RAW_FIELD_TO_METRIC = {
    ("response_time_hrs", "average"): "average_response_time_hrs",
    ("response_time_hrs", "sum"): "sum_response_time_hrs",
    ("response_time_hrs", "min"): "min_response_time_hrs",
    ("response_time_hrs", "max"): "max_response_time_hrs",
    ("resolution_time_hrs", "average"): "average_resolution_time_hrs",
    ("resolution_time_hrs", "sum"): "sum_resolution_time_hrs",
    ("resolution_time_hrs", "min"): "min_resolution_time_hrs",
    ("resolution_time_hrs", "max"): "max_resolution_time_hrs",
    ("customer_rating", "average"): "average_customer_rating",
    ("customer_rating", "sum"): "sum_customer_rating",
    ("customer_rating", "min"): "min_customer_rating",
    ("customer_rating", "max"): "max_customer_rating",
    ("ticket_id", "count"): "ticket_count",
}


class QueryFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: str
    operator: str
    value: Any = None

    @field_validator("field", mode="before")
    @classmethod
    def _norm_field(cls, v: Any) -> str:
        return str(v).strip().lower() if v is not None else ""

    @field_validator("operator", mode="before")
    @classmethod
    def _norm_operator(cls, v: Any) -> str:
        text = str(v).strip().lower() if v is not None else ""
        return OPERATOR_ALIASES.get(text, text)

    @field_validator("field")
    @classmethod
    def _check_field(cls, v: str) -> str:
        if v not in ALLOWED_FIELDS:
            raise ValueError(f"Unsupported field '{v}'. Allowed: {ALLOWED_FIELDS}")
        return v

    @field_validator("operator")
    @classmethod
    def _check_operator(cls, v: str) -> str:
        if v not in ALLOWED_OPERATORS:
            raise ValueError(f"Unsupported operator '{v}'. Allowed: {ALLOWED_OPERATORS}")
        return v

    @model_validator(mode="after")
    def _check_value(self) -> "QueryFilter":
        op = self.operator
        if op in ("not_null", "is_null"):
            return self
        if self.value is None:
            raise ValueError(f"Operator '{op}' on field '{self.field}' requires a value")
        if op == "date_range":
            if self.field != "created_at":
                raise ValueError("Operator 'date_range' is only valid for field 'created_at'")
            if str(self.value).strip().lower() not in DATE_PRESETS:
                raise ValueError(
                    f"Unsupported date_range preset '{self.value}'. Allowed: {DATE_PRESETS}"
                )
        if op == "between":
            if not isinstance(self.value, (list, tuple)) or len(self.value) != 2:
                raise ValueError("Operator 'between' requires a two-element list value")
        if op in ("in", "not_in"):
            if not isinstance(self.value, (list, tuple)) or len(self.value) == 0:
                raise ValueError(f"Operator '{op}' requires a non-empty list value")
        return self


class MetricFilter(BaseModel):
    """Post-aggregation filter applied to grouped metric values ("having" clause)."""

    model_config = ConfigDict(extra="forbid")

    operator: str
    value: float

    @field_validator("operator", mode="before")
    @classmethod
    def _norm_operator(cls, v: Any) -> str:
        text = str(v).strip().lower() if v is not None else ""
        return OPERATOR_ALIASES.get(text, text)

    @field_validator("operator")
    @classmethod
    def _check_operator(cls, v: str) -> str:
        if v not in ("gt", "gte", "lt", "lte", "eq", "neq"):
            raise ValueError("having.operator must be one of: gt, gte, lt, lte, eq, neq")
        return v


class QueryIntent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: str = "count"
    metric: Optional[str] = None
    filters: list[QueryFilter] = Field(default_factory=list)
    group_by: Optional[str] = None
    having: Optional[MetricFilter] = None
    sort_by: Optional[str] = None
    sort_order: Optional[str] = None
    limit: Optional[int] = None

    @field_validator("operation", mode="before")
    @classmethod
    def _norm_operation(cls, v: Any) -> str:
        text = str(v).strip().lower() if v is not None else "count"
        return OPERATION_ALIASES.get(text, text)

    @field_validator("operation")
    @classmethod
    def _check_operation(cls, v: str) -> str:
        if v not in ("count", "list", "aggregate"):
            raise ValueError(f"Unsupported operation '{v}'. Allowed: count, list, aggregate")
        return v

    @field_validator("metric", mode="before")
    @classmethod
    def _norm_metric(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        text = str(v).strip().lower()
        if text in ("", "none", "null"):
            return None
        return text

    @field_validator("group_by", mode="before")
    @classmethod
    def _norm_group_by(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        text = str(v).strip().lower()
        return None if text in ("", "none", "null") else text

    @field_validator("sort_by", mode="before")
    @classmethod
    def _norm_sort_by(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        text = str(v).strip().lower()
        return None if text in ("", "none", "null") else text

    @field_validator("sort_order", mode="before")
    @classmethod
    def _norm_sort_order(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        text = str(v).strip().lower()
        if text in ("", "none", "null"):
            return None
        if text in ("asc", "ascending"):
            return "ascending"
        if text in ("desc", "descending"):
            return "descending"
        return text

    @field_validator("limit", mode="before")
    @classmethod
    def _norm_limit(cls, v: Any) -> Optional[int]:
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "none", "null")):
            return None
        try:
            return int(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"limit must be an integer, got {v!r}") from exc

    @model_validator(mode="before")
    @classmethod
    def _normalize_semantics(cls, data: Any) -> Any:
        """Map common alternative shapes onto the canonical intent."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        raw_op = str(data.get("operation", "")).strip().lower()
        metric = data.get("metric")
        metric_text = str(metric).strip().lower() if metric is not None else None

        # average/sum/min/max/minimum/maximum operations with a raw field as metric
        agg_aliases = {"average": "average", "avg": "average", "mean": "average", "sum": "sum",
                       "min": "min", "minimum": "min", "max": "max", "maximum": "max"}
        if raw_op in agg_aliases and metric_text:
            mapped = RAW_FIELD_TO_METRIC.get((metric_text, agg_aliases[raw_op]))
            if mapped:
                data["metric"] = mapped
                data["operation"] = "aggregate"
                raw_op = "aggregate"
        if raw_op in ("group_by", "grouped_aggregation", "group") and not data.get("group_by"):
            if metric_text and metric_text in ALLOWED_FIELDS and metric_text not in ALLOWED_GROUP_FIELDS:
                data["group_by"] = metric_text
                data["metric"] = data.get("group_by_metric") or "ticket_count"
            data.pop("group_by_metric", None)
        if raw_op in ("top_n", "top", "bottom_n", "bottom"):
            if not data.get("sort_order"):
                data["sort_order"] = "ascending" if raw_op.startswith("bottom") else "descending"
            if not data.get("sort_by"):
                data["sort_by"] = "metric"
        # For list/count, a raw column name in "metric" is a common LLM slip. The metric
        # field is irrelevant for these operations, so fold it into sort_by instead of failing.
        op_norm = OPERATION_ALIASES.get(raw_op, raw_op)
        if op_norm == "list" and metric_text and metric_text not in ALLOWED_METRICS:
            if metric_text in ALLOWED_FIELDS and not data.get("sort_by"):
                data["sort_by"] = metric_text
            data["metric"] = None
        if op_norm == "count" and metric_text and metric_text not in ALLOWED_METRICS:
            data["metric"] = "ticket_count"

        # Preserve metric when group_by is set on a list/count request
        if data.get("group_by") and not data.get("metric"):
            data["metric"] = "ticket_count"
        if data.get("group_by") and data.get("operation") in (None, "count"):
            data["operation"] = "aggregate"
        return data

    @model_validator(mode="after")
    def _check_semantics(self) -> "QueryIntent":
        if self.operation == "aggregate":
            if not self.metric:
                raise ValueError("operation 'aggregate' requires a metric")
            if self.metric not in ALLOWED_METRICS:
                raise ValueError(f"Unsupported metric '{self.metric}'. Allowed: {ALLOWED_METRICS}")
        elif self.metric is not None and self.metric not in ALLOWED_METRICS:
            raise ValueError(f"Unsupported metric '{self.metric}'. Allowed: {ALLOWED_METRICS}")

        if self.group_by is not None and self.group_by not in ALLOWED_GROUP_FIELDS:
            raise ValueError(
                f"Unsupported group_by '{self.group_by}'. Allowed: {ALLOWED_GROUP_FIELDS}"
            )

        if self.having is not None:
            if self.group_by is None:
                raise ValueError("having requires group_by to be set")
            if self.operation != "aggregate":
                raise ValueError("having is only valid for aggregate operations")

        if self.sort_by is not None:
            allowed_sort = set(ALLOWED_FIELDS) | {"metric", "ticket_count"} | set(ALLOWED_METRICS)
            if self.sort_by not in allowed_sort:
                raise ValueError(f"Unsupported sort_by '{self.sort_by}'")

        if self.sort_order is not None and self.sort_order not in ("ascending", "descending"):
            raise ValueError("sort_order must be 'ascending' or 'descending'")

        if self.limit is not None and not (1 <= self.limit <= 1000):
            raise ValueError("limit must be between 1 and 1000")
        return self


def build_system_prompt(reference_time: Optional[datetime] = None, dataset_range: Optional[dict[str, str]] = None) -> str:
    ref = reference_time or get_reference_time()
    date_line = ""
    if dataset_range and dataset_range.get("min") and dataset_range.get("max"):
        date_line = (
            f"\nDataset created_at range: {dataset_range['min']} to {dataset_range['max']}."
        )
    return f"""You are a query interpreter for a customer support ticket analytics system.
Translate the user's English question into ONE JSON object describing a query intent.
Do NOT answer the question and do NOT compute numbers. Output JSON only.

Current reference datetime: {ref.isoformat(sep=" ", timespec="seconds")}.{date_line}

JSON schema:
{{
  "operation": "count" | "list" | "aggregate",
  "metric": one of {ALLOWED_METRICS} (required for aggregate, optional otherwise),
  "filters": [{{"field": <field>, "operator": <operator>, "value": <value or null>}}],
  "group_by": one of {ALLOWED_GROUP_FIELDS} or null,
  "having": {{"operator": "lt"|"lte"|"gt"|"gte"|"eq"|"neq", "value": <number>}} or null,
  "sort_by": "metric" or <field name> or null,
  "sort_order": "ascending" | "descending" | null,
  "limit": integer or null
}}

Allowed fields: {ALLOWED_FIELDS}
Allowed operators: {ALLOWED_OPERATORS}
For date filters use field "created_at":
- relative presets: {{"field":"created_at","operator":"date_range","value":"<preset>"}} where preset is one of {DATE_PRESETS}
- explicit range: {{"field":"created_at","operator":"between","value":["YYYY-MM-DD","YYYY-MM-DD"]}}
- exact day: {{"field":"created_at","operator":"eq","value":"YYYY-MM-DD"}}

Semantics:
- "unresolved" / "not resolved" means status != "Resolved" (operator "neq", value "Resolved").
- "open" means status == "Open". "escalated" means status == "Escalated".
- OPERATION RULES:
  * "how many", "count", "number of" -> "count".
  * "show", "list", "display", "find", "give me" tickets (a request to see tickets, not a count) -> "list".
  * For "list" and "count" set "metric" to null or "ticket_count". NEVER put a raw column such as "resolution_time_hrs" in "metric"; put raw columns in "sort_by".
- DATE RULES: Every time expression in the question MUST become a created_at filter. NEVER drop or ignore a time expression. Map phrases exactly: "this month" -> date_range "this_month"; "last month" -> "last_month"; "this week" -> "this_week"; "last week" -> "last_week"; "today" -> "today"; "yesterday" -> "yesterday"; "last 7 days" -> "last_7_days"; "last 30 days" -> "last_30_days"; "latest month" / "most recent month in the data" -> "latest_month"; "latest week" -> "latest_week". Always include the filter even when the dataset is historical; the system explains empty periods itself.
- "handled the most tickets" = aggregate, metric "ticket_count", group_by "agent_id", sort_order "descending", limit 1.
- "lowest average customer rating" = aggregate, metric "average_customer_rating", group_by "agent_id", sort_order "ascending", limit 1, plus a filter that customer_rating is not null is optional.
- "agents with average customer rating below 3" = aggregate, metric "average_customer_rating", group_by "agent_id", having {{"operator": "lt", "value": 3}}. Use "having" ONLY when the question explicitly states a numeric threshold on an aggregated value (below 3, above 4.5, at least 10, under 2). NEVER use "having" for "most" / "highest" / "lowest" / "top N" / "best" — use sort_order + limit instead. If no numeric threshold is mentioned, set "having" to null.
- "top five slowest resolved tickets" = list, filters status == "Resolved", metric null, sort_by "resolution_time_hrs", sort_order "descending", limit 5.
- "show unresolved High priority tickets" = list, filters priority == "High" AND status != "Resolved", metric null, sort_by "created_at", sort_order "ascending", limit 100.
- "resolved within 12 hours" / "not resolved within 12 hours" for Critical tickets = list, filters priority == "Critical" AND resolution_time_hrs > 12 (add status == "Resolved" only if the question says "resolved").
- "compare X across Y" = aggregate, metric average/max for X, group_by Y.
- Only use fields/operators/metrics listed above. Never invent fields.

Examples:
Q: "How many critical tickets are unresolved?"
{{"operation":"count","metric":"ticket_count","filters":[{{"field":"priority","operator":"eq","value":"Critical"}},{{"field":"status","operator":"neq","value":"Resolved"}}],"group_by":null,"sort_by":null,"sort_order":null,"limit":null}}
Q: "Which agent has the lowest average customer rating?"
{{"operation":"aggregate","metric":"average_customer_rating","filters":[],"group_by":"agent_id","sort_by":"metric","sort_order":"ascending","limit":1}}
Q: "What is the average resolution time for Billing tickets?"
{{"operation":"aggregate","metric":"average_resolution_time_hrs","filters":[{{"field":"category","operator":"eq","value":"Billing"}}],"group_by":null,"sort_by":null,"sort_order":null,"limit":null}}
Q: "Show all Critical tickets not resolved within 12 hours."
{{"operation":"list","metric":null,"filters":[{{"field":"priority","operator":"eq","value":"Critical"}},{{"field":"resolution_time_hrs","operator":"gt","value":12}}],"group_by":null,"sort_by":"resolution_time_hrs","sort_order":"descending","limit":100}}
Q: "How many tickets were created last month?"
{{"operation":"count","metric":"ticket_count","filters":[{{"field":"created_at","operator":"date_range","value":"last_month"}}],"group_by":null,"sort_by":null,"sort_order":null,"limit":null}}
Q: "Show agents with average customer ratings below 3."
{{"operation":"aggregate","metric":"average_customer_rating","filters":[],"group_by":"agent_id","having":{{"operator":"lt","value":3}},"sort_by":"metric","sort_order":"ascending","limit":null}}
Q: "What are the top five slowest resolved tickets?"
{{"operation":"list","metric":null,"filters":[{{"field":"status","operator":"eq","value":"Resolved"}}],"group_by":null,"having":null,"sort_by":"resolution_time_hrs","sort_order":"descending","limit":5}}
Q: "Show unresolved High priority tickets."
{{"operation":"list","metric":null,"filters":[{{"field":"priority","operator":"eq","value":"High"}},{{"field":"status","operator":"neq","value":"Resolved"}}],"group_by":null,"having":null,"sort_by":"created_at","sort_order":"ascending","limit":100}}
Q: "Which agent resolved the most tickets this month?"
{{"operation":"aggregate","metric":"ticket_count","filters":[{{"field":"status","operator":"eq","value":"Resolved"}},{{"field":"created_at","operator":"date_range","value":"this_month"}}],"group_by":"agent_id","having":null,"sort_by":"metric","sort_order":"descending","limit":1}}
Q: "Which agent handled the most tickets?"
{{"operation":"aggregate","metric":"ticket_count","filters":[],"group_by":"agent_id","having":null,"sort_by":"metric","sort_order":"descending","limit":1}}
"""


# Explicit time expressions in the question mapped to date presets. Used as a deterministic
# guardrail: if the model omits a date filter for a period the user clearly stated, we add it.
DATE_PHRASE_PATTERNS: list[tuple[str, str]] = [
    (r"\blatest\s+month\b|\bmost\s+recent\s+month\b|\blast\s+available\s+month\b", "latest_month"),
    (r"\blatest\s+week\b|\bmost\s+recent\s+week\b|\blast\s+available\s+week\b", "latest_week"),
    (r"\blast\s+30\s+days\b|\bpast\s+30\s+days\b", "last_30_days"),
    (r"\blast\s+7\s+days\b|\bpast\s+7\s+days\b|\bpast\s+week\b", "last_7_days"),
    (r"\bthis\s+month\b|\bcurrent\s+month\b", "this_month"),
    (r"\blast\s+month\b|\bprevious\s+month\b", "last_month"),
    (r"\bthis\s+week\b|\bcurrent\s+week\b", "this_week"),
    (r"\blast\s+week\b|\bprevious\s+week\b", "last_week"),
    (r"\btoday\b", "today"),
    (r"\byesterday\b", "yesterday"),
]

THRESHOLD_WORDS = re.compile(
    r"\b(below|above|under|over|less\s+than|more\s+than|at\s+least|at\s+most|greater\s+than|"
    r"fewer\s+than|exceed(?:s|ing)?|beyond|minimum|maximum)\b",
    re.IGNORECASE,
)


def infer_date_presets(question: str) -> list[str]:
    """Return date presets explicitly mentioned in the question."""
    text = question or ""
    found: list[str] = []
    for pattern, preset in DATE_PHRASE_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE) and preset not in found:
            found.append(preset)
    return found


def _post_process_intent(intent: QueryIntent, question: str) -> QueryIntent:
    """Apply deterministic guardrails for common small-model slips."""
    updates: dict[str, Any] = {}

    # 1) Never silently drop an explicitly stated time period. If the model already added any
    #    created_at filter (date_range, between, eq, ...), keep its interpretation untouched.
    has_date_filter = any(f.field == "created_at" for f in intent.filters)
    inferred = infer_date_presets(question)
    if inferred and not has_date_filter:
        new_filters = [f.model_dump() for f in intent.filters] + [
            {"field": "created_at", "operator": "date_range", "value": preset} for preset in inferred
        ]
        updates["filters"] = new_filters

    # 2) "having" expresses a numeric threshold on an aggregated value. If the question contains
    #    no number and no threshold wording, the clause is a model slip (e.g. using having eq 1
    #    to mean "top 1"); drop it so sorting/limit handle "most/highest/lowest".
    if intent.having is not None:
        has_number = re.search(r"\d", question or "") is not None
        has_threshold_word = THRESHOLD_WORDS.search(question or "") is not None
        if not has_number and not has_threshold_word:
            updates["having"] = None

    if not updates:
        return intent
    data = intent.model_dump()
    data.update(updates)
    return QueryIntent.model_validate(data)


def parse_question(
    question: str,
    llm: Any = None,
    reference_time: Optional[datetime] = None,
    dataset_range: Optional[dict[str, str]] = None,
) -> QueryIntent:
    """Call the LLM, validate its JSON with Pydantic, retry once on invalid output."""
    question = (question or "").strip()
    if not question:
        raise QueryParseError("Question must not be empty")

    client = llm if llm is not None else get_llm_client()
    system_prompt = build_system_prompt(reference_time=reference_time, dataset_range=dataset_range)

    try:
        raw = client.generate_json(system_prompt, question)
    except LLMError:
        raise
    except Exception as exc:  # unexpected client error
        raise LLMError(f"LLM call failed: {exc}") from exc

    try:
        return _post_process_intent(QueryIntent.model_validate(raw), question)
    except Exception as first_error:
        first_error_msg = str(first_error)
        logger.info("First LLM intent failed validation: %s", first_error_msg)

    retry_prompt = (
        f"{question}\n\n"
        f"Your previous JSON was invalid and was rejected with this validation error:\n{first_error_msg}\n\n"
        "Return a corrected JSON object that follows the schema exactly. Use only allowlisted fields, "
        "operators, and metrics. JSON only."
    )
    try:
        raw_retry = client.generate_json(system_prompt, retry_prompt)
    except LLMError:
        raise
    except Exception as exc:
        raise LLMError(f"LLM retry failed: {exc}") from exc

    try:
        return _post_process_intent(QueryIntent.model_validate(raw_retry), question)
    except Exception as second_error:
        raise QueryParseError(
            f"The AI model returned an invalid query interpretation twice. Details: {second_error}"
        ) from second_error


__all__ = [
    "QueryIntent",
    "QueryFilter",
    "MetricFilter",
    "QueryParseError",
    "parse_question",
    "build_system_prompt",
    "infer_date_presets",
    "METRIC_TO_FIELD",
]
