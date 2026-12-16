"""Tests for query schema validation, LLM parsing (mocked), execution and service flow."""
import datetime as dt

import pandas as pd
import pytest

from app.core.llm import LLMUnavailableError, extract_json
from app.core.query_executor import execute_intent
from app.core.query_parser import QueryIntent, QueryParseError, parse_question
from app.data import database
from app.services.query_service import QueryServiceError, answer_question


class FakeLLM:
    """Mock LLM: returns queued payloads (or raises queued exceptions) and records calls."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls: list[tuple[str, str]] = []

    def generate_json(self, system_prompt: str, user_prompt: str):
        self.calls.append((system_prompt, user_prompt))
        if not self.payloads:
            raise AssertionError("FakeLLM called more times than expected")
        payload = self.payloads.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return payload


# ---------- Pydantic schema validation ----------

def test_valid_intent_and_filter_validation():
    intent = QueryIntent.model_validate(
        {
            "operation": "count",
            "filters": [
                {"field": "priority", "operator": "eq", "value": "Critical"},
                {"field": "status", "operator": "neq", "value": "Resolved"},
            ],
            "metric": "ticket_count",
        }
    )
    assert intent.operation == "count"
    assert len(intent.filters) == 2
    assert intent.filters[1].operator == "neq"


@pytest.mark.parametrize(
    "payload",
    [
        {"operation": "count", "filters": [{"field": "password", "operator": "eq", "value": "x"}]},
        {"operation": "count", "filters": [{"field": "priority", "operator": "drop_table", "value": "x"}]},
        {"operation": "count", "filters": [{"field": "category", "operator": "eq", "value": "Billing", "extra": 1}]},
        {"operation": "delete", "filters": []},
        {"operation": "aggregate", "metric": "median_salary"},
        {"operation": "aggregate", "metric": "average_customer_rating", "group_by": "issue_summary"},
        {"operation": "count", "limit": 0},
        {"operation": "count", "limit": 5000},
        {"operation": "list", "sort_by": "password"},
        {"operation": "list", "sort_order": "sideways"},
        {"operation": "count", "filters": [{"field": "created_at", "operator": "date_range", "value": "next_century"}]},
        {"operation": "count", "filters": [{"field": "created_at", "operator": "date_range", "value": "today", "field2": 1}]},
        {"operation": "count", "filters": [{"field": "response_time_hrs", "operator": "eq", "value": None}]},
        {"operation": "count", "filters": [{"field": "ticket_id", "operator": "between", "value": [1]}]},
        {"operation": "count", "unknown_key": True},
    ],
)
def test_invalid_intents_are_rejected(payload):
    with pytest.raises(Exception):
        QueryIntent.model_validate(payload)


def test_schema_normalizes_aliases():
    # "filter" alias -> list; operator aliases
    intent = QueryIntent.model_validate(
        {"operation": "filter", "filters": [{"field": "priority", "operator": "=", "value": "High"}]}
    )
    assert intent.operation == "list"
    assert intent.filters[0].operator == "eq"

    # average + raw field metric -> canonical metric name
    intent = QueryIntent.model_validate({"operation": "average", "metric": "customer_rating", "group_by": "agent_id"})
    assert intent.operation == "aggregate"
    assert intent.metric == "average_customer_rating"
    assert intent.group_by == "agent_id"

    # top_n -> aggregate with descending order and metric sort
    intent = QueryIntent.model_validate({"operation": "top_n", "metric": "ticket_count", "group_by": "agent_id", "limit": 3})
    assert intent.operation == "aggregate"
    assert intent.sort_by == "metric"
    assert intent.sort_order == "descending"
    assert intent.limit == 3

    # group_by without explicit metric -> ticket_count aggregate
    intent = QueryIntent.model_validate({"operation": "count", "group_by": "category"})
    assert intent.operation == "aggregate"
    assert intent.metric == "ticket_count"

    # list with a raw column in metric -> metric dropped and folded into sort_by
    intent = QueryIntent.model_validate(
        {
            "operation": "list",
            "metric": "resolution_time_hrs",
            "filters": [{"field": "status", "operator": "eq", "value": "Resolved"}],
            "sort_order": "descending",
            "limit": 5,
        }
    )
    assert intent.operation == "list"
    assert intent.metric is None
    assert intent.sort_by == "resolution_time_hrs"
    assert intent.limit == 5

    # count with an irrelevant raw column metric -> falls back to ticket_count
    intent = QueryIntent.model_validate({"operation": "count", "metric": "resolution_time_hrs"})
    assert intent.operation == "count"
    assert intent.metric == "ticket_count"


# ---------- LLM parsing with mocks ----------

def test_parse_question_returns_validated_intent():
    fake = FakeLLM(
        [
            {
                "operation": "count",
                "metric": "ticket_count",
                "filters": [
                    {"field": "priority", "operator": "eq", "value": "Critical"},
                    {"field": "status", "operator": "neq", "value": "Resolved"},
                ],
                "group_by": None,
                "sort_by": None,
                "sort_order": None,
                "limit": None,
            }
        ]
    )
    intent = parse_question("How many critical tickets are unresolved?", llm=fake)
    assert intent.operation == "count"
    assert len(fake.calls) == 1
    system_prompt, user_prompt = fake.calls[0]
    assert "Allowed fields" in system_prompt
    assert user_prompt == "How many critical tickets are unresolved?"


def test_parse_question_retries_once_on_invalid_output():
    fake = FakeLLM(
        [
            {"operation": "count", "filters": [{"field": "salary", "operator": "eq", "value": 1}]},
            {"operation": "count", "metric": "ticket_count", "filters": []},
        ]
    )
    intent = parse_question("How many tickets?", llm=fake)
    assert intent.operation == "count"
    assert len(fake.calls) == 2
    assert "validation error" in fake.calls[1][1].lower()


def test_parse_question_raises_after_two_invalid_responses():
    bad = {"operation": "aggregate", "metric": "not_a_metric"}
    fake = FakeLLM([bad, bad])
    with pytest.raises(QueryParseError):
        parse_question("Something unsupported", llm=fake)
    assert len(fake.calls) == 2


def test_parse_question_propagates_llm_unavailable():
    fake = FakeLLM([LLMUnavailableError("Ollama is down")])
    with pytest.raises(LLMUnavailableError):
        parse_question("How many tickets?", llm=fake)


def test_parse_question_rejects_empty_question():
    with pytest.raises(QueryParseError):
        parse_question("   ", llm=FakeLLM([]))


def test_infer_date_presets_maps_phrases():
    from app.core.query_parser import infer_date_presets

    assert infer_date_presets("Which agent resolved the most tickets this month?") == ["this_month"]
    assert infer_date_presets("How many tickets were created last month?") == ["last_month"]
    assert infer_date_presets("How many tickets in the latest month?") == ["latest_month"]
    assert infer_date_presets("How many tickets in the latest week?") == ["latest_week"]
    assert infer_date_presets("Show tickets from the last 7 days") == ["last_7_days"]
    assert infer_date_presets("How many tickets are escalated?") == []


def test_parse_question_injects_missing_date_filter_without_duplicating():
    payload = {
        "operation": "aggregate",
        "metric": "ticket_count",
        "filters": [{"field": "status", "operator": "eq", "value": "Resolved"}],
        "group_by": "agent_id",
        "sort_by": "metric",
        "sort_order": "descending",
        "limit": 1,
    }
    intent = parse_question("Which agent resolved the most tickets this month?", llm=FakeLLM([payload]))
    date_filters = [f for f in intent.filters if f.field == "created_at"]
    assert len(date_filters) == 1
    assert date_filters[0].operator == "date_range" and date_filters[0].value == "this_month"

    payload_with_date = dict(payload)
    payload_with_date["filters"] = payload["filters"] + [
        {"field": "created_at", "operator": "date_range", "value": "latest_month"}
    ]
    intent2 = parse_question("Which agent resolved the most tickets this month?", llm=FakeLLM([payload_with_date]))
    date_filters2 = [f for f in intent2.filters if f.field == "created_at"]
    assert len(date_filters2) == 1
    assert date_filters2[0].value == "latest_month"  # model's explicit choice is preserved


def test_parse_question_drops_unjustified_having_but_keeps_threshold_having():
    bogus_having = {
        "operation": "aggregate",
        "metric": "ticket_count",
        "filters": [],
        "group_by": "agent_id",
        "having": {"operator": "eq", "value": 1},
        "sort_by": "metric",
        "sort_order": "descending",
        "limit": 1,
    }
    intent = parse_question("Which agent handled the most tickets?", llm=FakeLLM([bogus_having]))
    assert intent.having is None
    assert intent.limit == 1

    threshold_having = {
        "operation": "aggregate",
        "metric": "average_customer_rating",
        "filters": [],
        "group_by": "agent_id",
        "having": {"operator": "lt", "value": 3},
        "sort_by": "metric",
        "sort_order": "ascending",
    }
    intent2 = parse_question("Show agents with average customer ratings below 3.", llm=FakeLLM([threshold_having]))
    assert intent2.having is not None
    assert intent2.having.operator == "lt" and intent2.having.value == 3.0


def test_extract_json_tolerates_code_fences():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here you go: {"a": 2} thanks') == {"a": 2}
    with pytest.raises(Exception):
        extract_json("not json at all")


# ---------- Execution against actual dataset ----------

def test_count_execution_matches_pandas(ingested_db):
    df = database.load_tickets_df(ingested_db)
    expected = int(((df["priority"] == "Critical") & (df["status"] != "Resolved")).sum())
    intent = QueryIntent.model_validate(
        {
            "operation": "count",
            "metric": "ticket_count",
            "filters": [
                {"field": "priority", "operator": "eq", "value": "critical"},
                {"field": "status", "operator": "neq", "value": "Resolved"},
            ],
        }
    )
    result = execute_intent(intent, df)
    assert result["value"] == expected == 31


def test_grouped_aggregate_matches_pandas(ingested_db):
    df = database.load_tickets_df(ingested_db)
    expected = df.groupby("agent_id")["customer_rating"].mean().sort_values().index[0]
    intent = QueryIntent.model_validate(
        {
            "operation": "aggregate",
            "metric": "average_customer_rating",
            "filters": [{"field": "customer_rating", "operator": "not_null", "value": None}],
            "group_by": "agent_id",
            "sort_by": "metric",
            "sort_order": "ascending",
            "limit": 1,
        }
    )
    result = execute_intent(intent, df)
    assert len(result["rows"]) == 1
    assert result["rows"][0]["group"] == expected
    assert result["rows"][0]["value"] == pytest.approx(round(df.groupby("agent_id")["customer_rating"].mean()[expected], 4))


def test_resolution_time_aggregate_uses_only_resolved_tickets(ingested_db):
    df = database.load_tickets_df(ingested_db)
    billing = df[(df["category"] == "Billing") & (df["status"] == "Resolved")]
    expected = round(billing["resolution_time_hrs"].mean(), 4)
    intent = QueryIntent.model_validate(
        {
            "operation": "aggregate",
            "metric": "average_resolution_time_hrs",
            "filters": [{"field": "category", "operator": "eq", "value": "Billing"}],
        }
    )
    result = execute_intent(intent, df)
    assert result["value"] == pytest.approx(expected)
    assert result["tickets_considered"] == len(billing)


def test_list_execution_sort_and_limit(ingested_db):
    df = database.load_tickets_df(ingested_db)
    resolved = df[df["status"] == "Resolved"].sort_values("resolution_time_hrs", ascending=False)
    expected_ids = list(resolved["ticket_id"].head(5))
    intent = QueryIntent.model_validate(
        {
            "operation": "list",
            "filters": [{"field": "status", "operator": "eq", "value": "Resolved"}],
            "sort_by": "resolution_time_hrs",
            "sort_order": "descending",
            "limit": 5,
        }
    )
    result = execute_intent(intent, df)
    assert [r["ticket_id"] for r in result["rows"]] == expected_ids
    assert result["matched_tickets"] == 327
    assert result["truncated"] is True
    assert result["rows"][0]["resolution_time_hrs"] == 119.7


def test_in_contains_and_null_filters(ingested_db):
    df = database.load_tickets_df(ingested_db)
    intent = QueryIntent.model_validate(
        {
            "operation": "count",
            "filters": [
                {"field": "category", "operator": "in", "value": ["billing", "technical"]},
                {"field": "customer_rating", "operator": "not_null", "value": None},
            ],
        }
    )
    expected = int((df["category"].isin(["Billing", "Technical"]) & df["customer_rating"].notna()).sum())
    assert execute_intent(intent, df)["value"] == expected

    intent = QueryIntent.model_validate(
        {"operation": "list", "filters": [{"field": "issue_summary", "operator": "contains", "value": "invoice"}], "limit": 50}
    )
    result = execute_intent(intent, df)
    expected_rows = int(df["issue_summary"].str.contains("invoice", case=False).sum())
    assert result["matched_tickets"] == expected_rows
    assert all("invoice" in r["issue_summary"].lower() for r in result["rows"])

    intent = QueryIntent.model_validate(
        {"operation": "count", "filters": [{"field": "resolution_time_hrs", "operator": "is_null", "value": None}]}
    )
    assert execute_intent(intent, df)["value"] == 173


def test_having_filters_grouped_metric(ingested_db):
    from app.core.query_executor import format_answer

    df = database.load_tickets_df(ingested_db)
    means = df.groupby("agent_id")["customer_rating"].mean()
    expected_below = sorted([agent for agent, mean in means.items() if mean < 3.6])

    intent = QueryIntent.model_validate(
        {
            "operation": "aggregate",
            "metric": "average_customer_rating",
            "filters": [],
            "group_by": "agent_id",
            "having": {"operator": "lt", "value": 3.6},
            "sort_by": "metric",
            "sort_order": "ascending",
        }
    )
    result = execute_intent(intent, df)
    assert sorted(r["group"] for r in result["rows"]) == expected_below
    assert all(r["value"] < 3.6 for r in result["rows"])

    # No agent has an average rating below 3 in the actual dataset
    intent_none = QueryIntent.model_validate(
        {
            "operation": "aggregate",
            "metric": "average_customer_rating",
            "group_by": "agent_id",
            "having": {"operator": "lt", "value": 3},
        }
    )
    result_none = execute_intent(intent_none, df)
    assert result_none["rows"] == []
    answer = format_answer(intent_none, result_none)
    assert "No agent_id group" in answer and "< 3" in answer


def test_having_requires_group_by_and_aggregate():
    with pytest.raises(Exception):
        QueryIntent.model_validate({"operation": "aggregate", "metric": "average_customer_rating", "having": {"operator": "lt", "value": 3}})
    with pytest.raises(Exception):
        QueryIntent.model_validate(
            {"operation": "list", "group_by": "agent_id", "having": {"operator": "lt", "value": 3}}
        )
    with pytest.raises(Exception):
        QueryIntent.model_validate(
            {"operation": "aggregate", "metric": "average_customer_rating", "group_by": "agent_id", "having": {"operator": "drop", "value": 3}}
        )


def test_relative_date_query_current_month_is_empty_with_explanation(ingested_db):
    df = database.load_tickets_df(ingested_db)
    ref = dt.datetime(2026, 12, 15, 12, 0)
    intent = QueryIntent.model_validate(
        {
            "operation": "count",
            "filters": [{"field": "created_at", "operator": "date_range", "value": "this_month"}],
        }
    )
    result = execute_intent(intent, df, reference_time=ref)
    assert result["value"] == 0
    assert any("No tickets fall in that window" in n for n in result["notes"])

    latest = QueryIntent.model_validate(
        {
            "operation": "count",
            "filters": [{"field": "created_at", "operator": "date_range", "value": "latest_month"}],
        }
    )
    latest_result = execute_intent(latest, df, reference_time=ref)
    expected = int((df["created_at"].dt.strftime("%Y-%m") == "2024-03").sum())
    assert latest_result["value"] == expected == 188
    assert any("latest_month" in n for n in latest_result["notes"])


def test_answer_question_end_to_end_with_fake_llm(ingested_db):
    df = database.load_tickets_df(ingested_db)
    expected = int(((df["priority"] == "Critical") & (df["status"] != "Resolved")).sum())
    fake = FakeLLM(
        [
            {
                "operation": "count",
                "metric": "ticket_count",
                "filters": [
                    {"field": "priority", "operator": "eq", "value": "Critical"},
                    {"field": "status", "operator": "neq", "value": "Resolved"},
                ],
            }
        ]
    )
    response = answer_question("How many critical tickets are unresolved?", llm=fake)
    assert response["question"] == "How many critical tickets are unresolved?"
    assert str(expected) in response["answer"]
    assert response["data"] == [{"ticket_count": expected}]
    assert response["interpretation"]["operation"] == "count"
    assert response["execution_time_ms"] >= 0
    assert response["matched_tickets"] == expected


def test_answer_question_llm_unavailable_raises_503(ingested_db):
    fake = FakeLLM([LLMUnavailableError("Ollama is not reachable")])
    with pytest.raises(QueryServiceError) as exc_info:
        answer_question("How many tickets are open?", llm=fake)
    assert exc_info.value.status_code == 503
    assert exc_info.value.error_type == "llm_unavailable"


def test_answer_question_invalid_llm_twice_raises_422(ingested_db):
    bad = {"operation": "aggregate", "metric": "made_up_metric"}
    fake = FakeLLM([bad, bad])
    with pytest.raises(QueryServiceError) as exc_info:
        answer_question("What is the meaning of life?", llm=fake)
    assert exc_info.value.status_code == 422
    assert exc_info.value.error_type == "invalid_llm_output"


def test_answer_question_empty_raises(isolated_db):
    with pytest.raises(QueryServiceError) as exc_info:
        answer_question("  ", llm=FakeLLM([]))
    assert exc_info.value.status_code == 422


def test_answer_question_without_data_raises(isolated_db):
    with pytest.raises(QueryServiceError) as exc_info:
        answer_question("How many tickets?", llm=FakeLLM([]))
    assert exc_info.value.status_code == 503
    assert exc_info.value.error_type == "no_data"
