"""REST API tests using FastAPI TestClient. LLM calls are mocked; no running Ollama needed."""
import pytest
from fastapi.testclient import TestClient

from app.core.llm import LLMUnavailableError
from app.main import app
from tests.test_queries import FakeLLM


LLM_READY = {
    "provider": "ollama",
    "base_url": "http://localhost:11434",
    "model": "qwen2.5:3b",
    "available": True,
    "model_installed": True,
    "query_available": True,
    "models": ["qwen2.5:3b"],
    "error": None,
}
LLM_DOWN = {
    "provider": "ollama",
    "base_url": "http://localhost:11434",
    "model": "qwen2.5:3b",
    "available": False,
    "model_installed": False,
    "query_available": False,
    "models": [],
    "error": "Ollama is not reachable",
}


@pytest.fixture()
def client(isolated_db, actual_workbook, monkeypatch):
    """TestClient with lifespan startup ingestion into the isolated DB, LLM marked ready."""
    monkeypatch.setattr("app.api.routes.check_llm_availability", lambda: LLM_READY)
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["api"] == "ok"
    assert body["database"]["available"] is True
    assert body["ingestion"]["ingested"] is True
    assert body["ingestion"]["ticket_count"] == 500
    assert body["ingestion"]["summary"]["sheet_name"] == "in"
    assert body["llm"]["model"] == "qwen2.5:3b"
    assert body["natural_language_query_available"] is True


def test_health_when_llm_unavailable(client, monkeypatch):
    monkeypatch.setattr("app.api.routes.check_llm_availability", lambda: LLM_DOWN)
    body = client.get("/health").json()
    assert body["status"] == "ok"  # API still works without the LLM
    assert body["natural_language_query_available"] is False
    assert body["llm"]["available"] is False


def test_health_without_data(isolated_db, monkeypatch):
    monkeypatch.setattr("app.api.routes.check_llm_availability", lambda: LLM_READY)
    bare_client = TestClient(app)  # no lifespan -> no ingestion
    body = bare_client.get("/health").json()
    assert body["database"]["available"] is True
    assert body["ingestion"]["ingested"] is False
    assert body["ingestion"]["ticket_count"] == 0
    assert body["natural_language_query_available"] is False


def test_query_endpoint_with_mocked_llm(client, monkeypatch):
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
    monkeypatch.setattr("app.core.query_parser.get_llm_client", lambda: fake)
    response = client.post("/query", json={"question": "How many critical tickets are unresolved?"})
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "How many critical tickets are unresolved?"
    assert body["answer"] == "There are 31 tickets matching priority = Critical, status != Resolved."
    assert body["data"] == [{"ticket_count": 31}]
    assert body["interpretation"]["operation"] == "count"
    assert body["interpretation"]["filters"][0]["field"] == "priority"
    assert body["execution_time_ms"] >= 0


def test_query_endpoint_llm_unavailable_returns_503(client, monkeypatch):
    monkeypatch.setattr(
        "app.core.query_parser.get_llm_client",
        lambda: FakeLLM([LLMUnavailableError("Ollama is not reachable")]),
    )
    response = client.post("/query", json={"question": "How many tickets are open?"})
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["error_type"] == "llm_unavailable"
    assert "unavailable" in detail["message"].lower()


def test_query_endpoint_invalid_llm_output_returns_422(client, monkeypatch):
    bad = {"operation": "aggregate", "metric": "invented_metric"}
    monkeypatch.setattr("app.core.query_parser.get_llm_client", lambda: FakeLLM([bad, bad]))
    response = client.post("/query", json={"question": "Do something unsupported"})
    assert response.status_code == 422
    assert response.json()["detail"]["error_type"] == "invalid_llm_output"


def test_query_endpoint_empty_question_returns_422(client):
    response = client.post("/query", json={"question": ""})
    assert response.status_code == 422


def test_anomalies_endpoint(client):
    response = client.get("/anomalies", params={"as_of": "2024-04-01T00:00:00"})
    assert response.status_code == 200
    body = response.json()
    assert body["total_anomalies"] == 101
    assert body["filtered_count"] == 101
    assert body["by_severity"] == {"high": 91, "medium": 10}
    assert body["by_type"]["long_resolution_time"] == 21
    assert body["by_type"]["unresolved_high_priority"] == 80
    assert body["by_type"].get("long_response_time", 0) == 0
    first = body["anomalies"][0]
    for key in ("ticket_id", "anomaly_type", "severity", "description", "metric_value", "threshold", "recommendation"):
        assert key in first
    assert body["thresholds"]["unresolved_high_priority"]["as_of"] == "2024-04-01 00:00:00"


def test_anomalies_endpoint_filters(client):
    high = client.get("/anomalies", params={"severity": "high"}).json()
    assert high["filtered_count"] == 91
    assert all(a["severity"] == "high" for a in high["anomalies"])
    assert high["total_anomalies"] == 101

    long_res = client.get("/anomalies", params={"anomaly_type": "long_resolution_time"}).json()
    assert long_res["filtered_count"] == 21
    assert all(a["anomaly_type"] == "long_resolution_time" for a in long_res["anomalies"])

    combined = client.get(
        "/anomalies", params={"severity": "medium", "anomaly_type": "long_resolution_time"}
    ).json()
    assert combined["filtered_count"] == 10
    assert all(a["severity"] == "medium" and a["anomaly_type"] == "long_resolution_time" for a in combined["anomalies"])

    assert client.get("/anomalies", params={"severity": "critical"}).status_code == 422


def test_anomalies_endpoint_as_of_changes_unresolved_age(client):
    body = client.get("/anomalies", params={"as_of": "2024-01-01T09:00:00"}).json()
    assert body["by_type"].get("unresolved_high_priority", 0) == 0
    assert body["by_type"]["long_resolution_time"] == 21


def test_tickets_pagination(client):
    first = client.get("/tickets", params={"page": 1, "page_size": 10}).json()
    assert first["total"] == 500
    assert first["total_pages"] == 50
    assert len(first["tickets"]) == 10
    assert first["tickets"][0]["ticket_id"] == "TKT-001"

    second = client.get("/tickets", params={"page": 2, "page_size": 10}).json()
    assert len(second["tickets"]) == 10
    first_ids = {t["ticket_id"] for t in first["tickets"]}
    second_ids = {t["ticket_id"] for t in second["tickets"]}
    assert first_ids.isdisjoint(second_ids)

    last = client.get("/tickets", params={"page": 50, "page_size": 10}).json()
    assert len(last["tickets"]) == 10

    out_of_range = client.get("/tickets", params={"page": 99, "page_size": 10}).json()
    assert out_of_range["tickets"] == []

    assert client.get("/tickets", params={"page": 0}).status_code == 422
    assert client.get("/tickets", params={"page_size": 0}).status_code == 422
    assert client.get("/tickets", params={"page_size": 1000}).status_code == 422


def test_tickets_filters_and_details(client):
    critical = client.get("/tickets", params={"priority": "Critical", "page_size": 200}).json()
    assert critical["total"] == 55
    assert all(t["priority"] == "Critical" for t in critical["tickets"])

    billing_open = client.get("/tickets", params={"category": "Billing", "status": "Open"}).json()
    assert all(t["category"] == "Billing" and t["status"] == "Open" for t in billing_open["tickets"])

    agent = client.get("/tickets", params={"agent_id": "agt-09", "page_size": 100}).json()
    assert agent["total"] == 50
    assert all(t["agent_id"] == "AGT-09" for t in agent["tickets"])

    search = client.get("/tickets", params={"search": "TKT-001"}).json()
    assert search["total"] == 1
    ticket = search["tickets"][0]
    assert ticket["ticket_id"] == "TKT-001"
    assert ticket["category"] == "General"
    assert ticket["customer_rating"] == 4.0
    assert ticket["resolution_time_hrs"] == 7.8

    # Unresolved tickets return null for resolution time and rating
    open_ticket = client.get("/tickets", params={"search": "TKT-005"}).json()["tickets"][0]
    assert open_ticket["status"] == "Open"
    assert open_ticket["resolution_time_hrs"] is None
    assert open_ticket["customer_rating"] is None

    issue = client.get("/tickets", params={"search": "invoice"}).json()
    assert issue["total"] > 0
    assert all("invoice" in t["issue_summary"].lower() for t in issue["tickets"])

    sorted_desc = client.get(
        "/tickets", params={"status": "Resolved", "sort_by": "resolution_time_hrs", "sort_order": "desc", "page_size": 5}
    ).json()
    assert [t["ticket_id"] for t in sorted_desc["tickets"][:3]] == ["TKT-108", "TKT-369", "TKT-130"]
    assert sorted_desc["tickets"][0]["resolution_time_hrs"] == 119.7

    assert client.get("/tickets", params={"priority": "Urgent"}).status_code == 422
    assert client.get("/tickets", params={"sort_by": "drop_table"}).status_code == 422


def test_analytics_summary_endpoint(client):
    response = client.get("/analytics/summary")
    assert response.status_code == 200
    body = response.json()
    summary = body["summary"]
    assert summary["total_tickets"] == 500
    assert summary["open_tickets"] == 111
    assert summary["resolved_tickets"] == 327
    assert summary["escalated_tickets"] == 62
    assert summary["critical_tickets"] == 55
    assert summary["average_response_time_hrs"] == 2.62
    assert summary["average_resolution_time_hrs"] == 19.16
    assert summary["average_customer_rating"] == 3.75
    assert summary["rated_tickets"] == 327
    assert body["tickets_by_category"] == [
        {"category": "General", "ticket_count": 189},
        {"category": "Billing", "ticket_count": 159},
        {"category": "Technical", "ticket_count": 152},
    ]
    assert len(body["agent_performance"]) == 12
    assert body["lowest_rated_agents"][0]["agent_id"] == "AGT-08"
    assert len(body["monthly_distribution"]) == 3


def test_ingest_endpoint_skips_then_forces(client):
    skipped = client.post("/ingest").json()
    assert skipped["skipped"] is True
    assert skipped["source_file"] == "AI_Intern_support_tickets.xlsx"

    forced = client.post("/ingest", json={"force": True}).json()
    assert forced["skipped"] is False
    assert forced["total_rows_read"] == 500
    assert forced["valid_records"] == 500
    assert forced["successful_insertions"] == 500
    assert forced["sheet_name"] == "in"

    assert client.get("/health").json()["ingestion"]["ticket_count"] == 500


def test_endpoints_return_503_when_no_data(isolated_db, monkeypatch):
    monkeypatch.setattr("app.api.routes.check_llm_availability", lambda: LLM_READY)
    bare_client = TestClient(app)  # no lifespan, empty DB
    assert bare_client.get("/analytics/summary").status_code == 503
    assert bare_client.get("/anomalies").status_code == 503


def test_openapi_docs_available(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    for path in ("/health", "/query", "/anomalies", "/tickets", "/analytics/summary", "/ingest"):
        assert path in schema["paths"]
