"""FastAPI application entrypoint."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.data.database import init_db
from app.data.ingestion import ensure_ingested

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    status = ensure_ingested()
    logger.info("Startup complete. Ingested=%s, tickets=%s", status.get("ingested"), status.get("ticket_count"))
    yield


app = FastAPI(
    title="AI Support Intelligence API",
    description=(
        "AI-powered customer support analytics: Excel ingestion, natural language querying "
        "(LLM interprets, Python executes), analytics and explainable anomaly detection."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
