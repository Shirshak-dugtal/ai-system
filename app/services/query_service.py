"""Orchestrates the natural language query flow:

question -> LLM intent -> Pydantic validation -> Pandas execution -> formatted answer.
"""
import logging
import time
from datetime import datetime
from typing import Any, Optional

import pandas as pd

from app.core.llm import LLMResponseError, LLMUnavailableError
from app.core.query_executor import QueryExecutionError, execute_intent, format_answer
from app.core.query_parser import QueryParseError, parse_question
from app.data.database import load_tickets_df

logger = logging.getLogger(__name__)


class QueryServiceError(Exception):
    def __init__(self, message: str, status_code: int = 422, error_type: str = "query_error"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type


def answer_question(
    question: str,
    db_path: Optional[Any] = None,
    llm: Any = None,
    reference_time: Optional[datetime] = None,
) -> dict[str, Any]:
    """Answer a natural language question using the stored ticket data."""
    started = time.perf_counter()
    question = (question or "").strip()
    if not question:
        raise QueryServiceError("Question must not be empty.", status_code=422, error_type="invalid_question")

    df = load_tickets_df(db_path)
    if df.empty:
        raise QueryServiceError(
            "No ticket data is available. Ingest the workbook first via POST /ingest.",
            status_code=503,
            error_type="no_data",
        )

    dataset_range = {
        "min": df["created_at"].min().isoformat(sep=" ") if df["created_at"].notna().any() else None,
        "max": df["created_at"].max().isoformat(sep=" ") if df["created_at"].notna().any() else None,
    }

    try:
        intent = parse_question(
            question,
            llm=llm,
            reference_time=reference_time,
            dataset_range=dataset_range,
        )
    except LLMUnavailableError as exc:
        raise QueryServiceError(
            f"Natural language query is unavailable: {exc}",
            status_code=503,
            error_type="llm_unavailable",
        ) from exc
    except (QueryParseError, LLMResponseError) as exc:
        raise QueryServiceError(
            f"Could not interpret the question: {exc}",
            status_code=422,
            error_type="invalid_llm_output",
        ) from exc
    except Exception as exc:  # other LLM errors
        raise QueryServiceError(
            f"LLM query interpretation failed: {exc}",
            status_code=502,
            error_type="llm_error",
        ) from exc

    try:
        result = execute_intent(intent, df, reference_time=reference_time)
    except QueryExecutionError as exc:
        raise QueryServiceError(
            f"Could not execute the interpreted query: {exc}",
            status_code=422,
            error_type="execution_error",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected query execution error")
        raise QueryServiceError(
            f"Unexpected error while executing the query: {exc}",
            status_code=500,
            error_type="execution_error",
        ) from exc

    answer = format_answer(intent, result)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    return {
        "question": question,
        "interpretation": intent.model_dump(),
        "answer": answer,
        "data": result["rows"],
        "applied_filters": result["applied_filters"],
        "matched_tickets": result["matched_tickets"],
        "notes": result["notes"],
        "execution_time_ms": elapsed_ms,
    }
