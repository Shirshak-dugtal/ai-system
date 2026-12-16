"""Application configuration loaded from environment variables / .env."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings:
    """Mutable settings object (tests may monkeypatch attributes)."""

    def __init__(self) -> None:
        self.excel_path = Path(os.getenv("SUPPORT_EXCEL_PATH", str(BASE_DIR / "AI_Intern_support_tickets.xlsx")))
        self.db_path = Path(os.getenv("DB_PATH", str(BASE_DIR / "data" / "support_tickets.db")))

        self.llm_provider = os.getenv("LLM_PROVIDER", "ollama").lower()
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        # Generous default: the first request after the model is unloaded may need to load
        # the model into memory (observed ~60s cold start for qwen2.5:3b on the build machine).
        self.llm_timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))

        self.api_host = os.getenv("API_HOST", "127.0.0.1")
        self.api_port = int(os.getenv("API_PORT", "8000"))
        self.streamlit_port = int(os.getenv("STREAMLIT_PORT", "8501"))
        self.api_base_url = os.getenv("API_BASE_URL", f"http://{self.api_host}:{self.api_port}")

        # Optional fixed reference time (ISO format). When unset, the current system time is used.
        self.reference_time = os.getenv("REFERENCE_TIME") or None

        # Anomaly detection thresholds (configurable).
        self.iqr_multiplier = float(os.getenv("ANOMALY_IQR_MULTIPLIER", "1.5"))
        self.iqr_extreme_multiplier = float(os.getenv("ANOMALY_IQR_EXTREME_MULTIPLIER", "3.0"))
        self.unresolved_high_priority_age_hrs = float(os.getenv("ANOMALY_UNRESOLVED_AGE_HRS", "24"))


settings = Settings()


def reset_settings() -> None:
    """Re-read environment variables into the shared settings object."""
    fresh = Settings()
    for key, value in fresh.__dict__.items():
        setattr(settings, key, value)


def get_reference_time():
    """Return the configured reference datetime, or current local time."""
    from datetime import datetime

    if settings.reference_time:
        return datetime.fromisoformat(settings.reference_time)
    return datetime.now()
