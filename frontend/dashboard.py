"""Streamlit dashboard for AI Support Intelligence.

All data comes from the FastAPI backend via HTTP; the frontend performs no analytics itself.
Run with: streamlit run frontend/dashboard.py
"""
import os
import textwrap

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 90

st.set_page_config(page_title="AI Support Intelligence", page_icon="🎫", layout="wide")

# Local backend: ignore system proxy settings so localhost requests always reach FastAPI.
_session = requests.Session()
_session.trust_env = False


def api_get(path: str, params: dict | None = None):
    response = _session.get(f"{API_BASE_URL}{path}", params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict | None = None, params: dict | None = None):
    response = _session.post(f"{API_BASE_URL}{path}", json=payload, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def show_api_error(exc: Exception, action: str) -> None:
    detail = None
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        try:
            body = exc.response.json()
            detail = body.get("detail", body)
            if isinstance(detail, dict):
                detail = detail.get("message", detail)
        except ValueError:
            detail = exc.response.text[:300]
    st.error(f"Could not {action}. {detail or exc}")
    if isinstance(exc, requests.ConnectionError):
        st.info(f"Make sure the FastAPI backend is running at {API_BASE_URL} (start everything with `python run.py`).")


def load_health():
    try:
        return api_get("/health")
    except Exception as exc:  # noqa: BLE001
        show_api_error(exc, "connect to the backend")
        return None


# ---------------- Sidebar ----------------
st.sidebar.title("🎫 AI Support Intelligence")
st.sidebar.caption("Customer support analytics with an LLM query engine")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "AI Assistant", "Anomaly Detection", "Ticket Explorer"],
)
health = load_health()
if health:
    ingestion = health.get("ingestion", {})
    llm = health.get("llm", {})
    st.sidebar.divider()
    st.sidebar.write(f"**Tickets loaded:** {ingestion.get('ticket_count', 0)}")
    if health.get("natural_language_query_available"):
        st.sidebar.success(f"LLM ready ({llm.get('model')})")
    else:
        st.sidebar.warning("LLM not ready")
        with st.sidebar.expander("LLM status"):
            st.write(llm.get("error") or "Ollama or the configured model is unavailable.")
            st.caption(
                "Install Ollama from https://ollama.com, then run "
                f"`ollama pull {llm.get('model', 'qwen2.5:3b')}`."
            )


if not health:
    st.stop()

# ---------------- Overview ----------------
if page == "Overview":
    st.title("Overview Dashboard")
    st.caption("Key metrics calculated directly from the ingested ticket dataset.")

    try:
        analytics = api_get("/analytics/summary")
    except Exception as exc:  # noqa: BLE001
        show_api_error(exc, "load analytics")
        st.stop()

    summary = analytics["summary"]
    st.caption(
        f"Dataset range: {summary['date_range']['min']} → {summary['date_range']['max']} "
        f"| Rated tickets: {summary['rated_tickets']}"
    )

    row1 = st.columns(4)
    row1[0].metric("Total Tickets", summary["total_tickets"])
    row1[1].metric("Open", summary["open_tickets"])
    row1[2].metric("Resolved", summary["resolved_tickets"])
    row1[3].metric("Escalated", summary["escalated_tickets"])

    row2 = st.columns(4)
    row2[0].metric("Critical Tickets", summary["critical_tickets"])
    row2[1].metric("Avg Response Time (hrs)", summary["average_response_time_hrs"])
    row2[2].metric("Avg Resolution Time (hrs)", summary["average_resolution_time_hrs"])
    row2[3].metric("Avg Customer Rating", summary["average_customer_rating"])

    st.caption(
        "Average resolution time uses resolved tickets with a recorded resolution time only; "
        "average rating uses non-null ratings only."
    )
    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Tickets by Status")
        status_df = pd.DataFrame(analytics["tickets_by_status"])
        if not status_df.empty:
            st.bar_chart(status_df.set_index("status")["ticket_count"], color="#4C78A8")
    with col2:
        st.subheader("Tickets by Priority")
        priority_df = pd.DataFrame(analytics["tickets_by_priority"])
        if not priority_df.empty:
            st.bar_chart(priority_df.set_index("priority")["ticket_count"], color="#F58518")
    with col3:
        st.subheader("Tickets by Category")
        category_df = pd.DataFrame(analytics["tickets_by_category"])
        if not category_df.empty:
            st.bar_chart(category_df.set_index("category")["ticket_count"], color="#54A24B")

    st.subheader("Ticket Trends Over Time (by created_at month)")
    monthly_df = pd.DataFrame(analytics["monthly_distribution"])
    if not monthly_df.empty:
        st.line_chart(monthly_df.set_index("month")["ticket_count"], color="#72B7B2")
    else:
        st.info("No dated tickets available for trend chart.")

    st.subheader("Resolution Time by Category (resolved tickets)")
    res_cat = pd.DataFrame(analytics["resolution_time_by_category"])
    if not res_cat.empty:
        st.dataframe(res_cat, width="stretch", hide_index=True)

    st.subheader("Agent Performance")
    agents_df = pd.DataFrame(analytics["agent_performance"])
    if not agents_df.empty:
        # "rated_tickets" stays in the API response; dropping it here keeps the table within the page width.
        st.dataframe(
            agents_df.drop(columns=["rated_tickets"], errors="ignore"),
            width="stretch",
            hide_index=True,
        )

    st.subheader("Lowest Rated Agents")
    lowest_df = pd.DataFrame(analytics["lowest_rated_agents"])
    if not lowest_df.empty:
        st.dataframe(
            lowest_df[
                [
                    "agent_id",
                    "average_customer_rating",
                    "rated_tickets",
                    "resolved_tickets",
                    "ticket_count",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

# ---------------- AI Assistant ----------------
elif page == "AI Assistant":
    st.title("AI Assistant")
    st.caption(
        "Ask a question in plain English. The LLM only interprets your question into a structured query; "
        "the answer is calculated from the ticket database by Python."
    )

    if not health.get("natural_language_query_available"):
        st.warning(
            "Natural language queries are currently unavailable. "
            + str(health.get("llm", {}).get("error") or "Check the Ollama service and configured model.")
        )

    with st.form("ask_form"):
        question = st.text_input(
            "Your question",
            placeholder="e.g. Which agent has the lowest average customer rating?",
        )
        submitted = st.form_submit_button("Ask", type="primary")

    with st.expander("Example questions"):
        st.markdown(
            "\n".join(
                f"- {q}"
                for q in [
                    "How many tickets are currently open?",
                    "How many critical tickets are unresolved?",
                    "Which agent resolved the most tickets?",
                    "Which agent has the lowest average customer rating?",
                    "What is the average customer rating for Technical category tickets?",
                    "Show all Critical tickets not resolved within 12 hours.",
                    "What is the average resolution time for Billing tickets?",
                    "Which category has the highest number of tickets?",
                    "How many tickets are escalated?",
                    "What is the average response time?",
                    "Which agent handled the most tickets?",
                    "Show unresolved High priority tickets.",
                    "What are the top five slowest resolved tickets?",
                    "Compare resolution times across categories.",
                    "How many tickets were created in the latest month?",
                ]
            )
        )

    if submitted:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Interpreting your question and calculating results..."):
                try:
                    result = api_post("/query", {"question": question.strip()})
                    st.session_state["last_query"] = result
                except requests.HTTPError as exc:
                    st.session_state.pop("last_query", None)
                    show_api_error(exc, "answer the question")
                except Exception as exc:  # noqa: BLE001
                    st.session_state.pop("last_query", None)
                    show_api_error(exc, "answer the question")

    result = st.session_state.get("last_query")
    if result:
        st.subheader("Answer")
        st.success(result["answer"])
        st.caption(f"Computed in {result['execution_time_ms']} ms from {result.get('matched_tickets', 0)} matching ticket(s).")

        for note in result.get("notes", []):
            st.info(note)

        data = result.get("data") or []
        if data:
            st.subheader("Query Results")
            st.dataframe(pd.DataFrame(data), width="stretch", hide_index=True)
        else:
            st.info("The query returned no rows. See the answer and notes above.")

        with st.expander("How the question was interpreted"):
            interpretation = result.get("interpretation", {})
            st.json(interpretation)
            if result.get("applied_filters"):
                st.write("**Applied filters:** " + "; ".join(result["applied_filters"]))

# ---------------- Anomalies ----------------
elif page == "Anomaly Detection":
    st.title("Anomaly Detection")
    st.caption(
        "Explainable statistical rules: IQR outliers for resolution/response times and an age threshold "
        "for unresolved High/Critical tickets."
    )

    col1, col2 = st.columns(2)
    with col1:
        severity_filter = st.selectbox("Severity", ["All", "high", "medium"])
    with col2:
        type_filter = st.selectbox(
            "Anomaly type",
            ["All", "long_resolution_time", "unresolved_high_priority", "long_response_time"],
        )

    params = {}
    if severity_filter != "All":
        params["severity"] = severity_filter
    if type_filter != "All":
        params["anomaly_type"] = type_filter

    try:
        result = api_get("/anomalies", params=params or None)
    except Exception as exc:  # noqa: BLE001
        show_api_error(exc, "load anomalies")
        st.stop()

    st.metric("Total Detected Anomalies", result["total_anomalies"])
    if params:
        st.caption(f"Filters active — showing {result['filtered_count']} matching anomaly record(s).")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Severity Distribution")
        sev_df = pd.DataFrame(
            [{"severity": k, "count": v} for k, v in result["by_severity"].items()]
        )
        if not sev_df.empty:
            st.bar_chart(sev_df.set_index("severity")["count"], color="#E45756")
        else:
            st.write("No anomalies detected.")
    with col2:
        st.subheader("Anomaly Type Distribution")
        type_labels = {
            "long_resolution_time": "Long resolution",
            "unresolved_high_priority": "Unresolved high",
            "long_response_time": "Long response",
        }
        type_df = pd.DataFrame(
            [
                {"anomaly_type": type_labels.get(k, k), "count": v}
                for k, v in result["by_type"].items()
            ]
        )
        if not type_df.empty:
            st.bar_chart(type_df.set_index("anomaly_type")["count"], color="#B279A2")
        else:
            st.write("No anomalies detected.")

    st.subheader("Detection Thresholds")
    thresholds = result.get("thresholds", {})
    tcol1, tcol2, tcol3 = st.columns(3)
    res_stats = (thresholds.get("long_resolution_time") or {}).get("stats")
    resp_stats = (thresholds.get("long_response_time") or {}).get("stats")
    unres = thresholds.get("unresolved_high_priority") or {}
    with tcol1:
        if res_stats:
            st.markdown(
                f"**Long resolution time (IQR)**\n\n"
                f"- Q1: {res_stats['q1']} h | Q3: {res_stats['q3']} h | IQR: {res_stats['iqr']} h\n"
                f"- Upper threshold: **{res_stats['upper_threshold']} h**\n"
                f"- Resolved tickets analysed: {res_stats['sample_size']}"
            )
        else:
            st.write("Long resolution time: not enough resolved tickets.")
    with tcol2:
        st.markdown(
            f"**Unresolved high-priority tickets**\n\n"
            f"- Priority: High or Critical\n"
            f"- Status: not Resolved\n"
            f"- Age threshold: **{unres.get('age_threshold_hrs')} h**\n"
            f"- Reference time: {unres.get('as_of')}"
        )
    with tcol3:
        if resp_stats:
            st.markdown(
                f"**Long response time (IQR)**\n\n"
                f"- Q1: {resp_stats['q1']} h | Q3: {resp_stats['q3']} h | IQR: {resp_stats['iqr']} h\n"
                f"- Upper threshold: **{resp_stats['upper_threshold']} h**\n"
                f"- Tickets analysed: {resp_stats['sample_size']}"
            )
        else:
            st.write("Long response time: not enough tickets.")

    st.subheader("Detailed Anomaly Records")
    anomalies = result.get("anomalies") or []
    if not anomalies:
        st.info("No anomalies match the current filters.")
    else:
        def _short_reason(a: dict) -> str:
            atype = a.get("anomaly_type")
            value = float(a.get("metric_value", 0.0))
            threshold = float(a.get("threshold", 0.0))
            if atype == "long_resolution_time":
                return f"Resolution {value:.1f}h > {threshold:.1f}h threshold"
            if atype == "long_response_time":
                return f"Response {value:.1f}h > {threshold:.1f}h threshold"
            return f"{a.get('priority')} / {a.get('status')} for {value:.1f}h (> {threshold:g}h)"

        table = pd.DataFrame(
            [
                {
                    "ticket_id": a["ticket_id"],
                    "anomaly_type": a["anomaly_type"],
                    "severity": a["severity"],
                    "metric_value": a["metric_value"],
                    "threshold": a["threshold"],
                    "reason": _short_reason(a),
                    "recommendation": textwrap.shorten(
                        a["recommendation"], width=38, placeholder="…"
                    ),
                }
                for a in anomalies
            ]
        )
        st.dataframe(
            table,
            width="stretch",
            hide_index=True,
            column_config={
                "ticket_id": st.column_config.TextColumn("ticket_id", width=80),
                "anomaly_type": st.column_config.TextColumn("anomaly_type", width=150),
                "severity": st.column_config.TextColumn("severity", width=75),
                "metric_value": st.column_config.NumberColumn("metric_value", width=90),
                "threshold": st.column_config.NumberColumn("threshold", width=80),
                "reason": st.column_config.TextColumn("Reason for detection", width=265),
                "recommendation": st.column_config.TextColumn("Recommendation (summary)", width=245),
            },
        )

        st.subheader("Inspect an Anomaly")
        labels = [
            f"{a['ticket_id']} — {a['anomaly_type']} ({a['severity']})" for a in anomalies
        ]
        selected = st.selectbox("Select a ticket to view the full explanation", labels)
        if selected:
            anomaly = anomalies[labels.index(selected)]
            st.markdown(
                f"**{anomaly['ticket_id']}** | type: `{anomaly['anomaly_type']}` | severity: "
                f"**{anomaly['severity']}** | category: {anomaly.get('category') or 'N/A'} | priority: "
                f"{anomaly.get('priority') or 'N/A'} | agent: {anomaly.get('agent_id') or 'N/A'}"
            )
            st.write(f"**Reason for detection:** {anomaly['description']}")
            st.write(
                f"**Metric:** `{anomaly['metric_name']}` = {anomaly['metric_value']} "
                f"(threshold: {anomaly['threshold']})"
            )
            st.info(f"**Recommendation:** {anomaly['recommendation']}")

# ---------------- Ticket Explorer ----------------
elif page == "Ticket Explorer":
    st.title("Ticket Explorer")
    st.caption("Browse and filter individual tickets stored in SQLite.")

    with st.form("ticket_filters"):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            search = st.text_input("Search ticket ID / issue summary")
        with col2:
            priority = st.selectbox("Priority", ["All", "Low", "Medium", "High", "Critical"])
        with col3:
            category = st.selectbox("Category", ["All", "Billing", "Technical", "General"])
        with col4:
            status = st.selectbox("Status", ["All", "Open", "Resolved", "Escalated"])

        col5, col6, col7 = st.columns([2, 1, 1])
        with col5:
            agent_id = st.text_input("Agent ID (e.g. AGT-03)")
        with col6:
            page_size = st.selectbox("Rows per page", [10, 20, 50, 100], index=1)
        with col7:
            apply_filters = st.form_submit_button("Apply filters", type="primary")

    if "ticket_page" not in st.session_state:
        st.session_state["ticket_page"] = 1
    if apply_filters:
        st.session_state["ticket_page"] = 1

    params = {"page": st.session_state["ticket_page"], "page_size": page_size}
    if search.strip():
        params["search"] = search.strip()
    if priority != "All":
        params["priority"] = priority
    if category != "All":
        params["category"] = category
    if status != "All":
        params["status"] = status
    if agent_id.strip():
        params["agent_id"] = agent_id.strip()

    try:
        result = api_get("/tickets", params=params)
    except Exception as exc:  # noqa: BLE001
        show_api_error(exc, "load tickets")
        st.stop()

    st.caption(f"{result['total']} ticket(s) match — page {result['page']} of {max(result['total_pages'], 1)}")
    tickets_df = pd.DataFrame(result["tickets"])
    if tickets_df.empty:
        st.info("No tickets match the current filters.")
    else:
        st.dataframe(tickets_df, width="stretch", hide_index=True)

    nav1, nav2, nav3 = st.columns([1, 2, 1])
    with nav1:
        if st.button("← Previous", disabled=result["page"] <= 1):
            st.session_state["ticket_page"] -= 1
            st.rerun()
    with nav3:
        if st.button("Next →", disabled=result["page"] >= max(result["total_pages"], 1)):
            st.session_state["ticket_page"] += 1
            st.rerun()

    st.divider()
    st.subheader("Ticket Details")
    ticket_id = st.text_input("Enter a ticket ID to view its full details", placeholder="TKT-001")
    if ticket_id.strip():
        try:
            found = api_get("/tickets", params={"search": ticket_id.strip(), "page_size": 50})
            match = next(
                (t for t in found["tickets"] if t["ticket_id"].lower() == ticket_id.strip().lower()),
                None,
            )
        except Exception as exc:  # noqa: BLE001
            show_api_error(exc, "load ticket details")
            match = None
        if match:
            for key, value in match.items():
                st.write(f"**{key}:** {value if value is not None else '—'}")
        else:
            st.info(f"No ticket found with ID '{ticket_id.strip()}'.")
