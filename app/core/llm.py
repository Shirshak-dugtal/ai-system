"""LLM client abstraction. Ollama is the default local provider.

The query engine only depends on the small interface:
  - generate_json(system_prompt, user_prompt) -> dict
  - check_availability() -> dict
so another provider can be added later without touching the parser/executor.
"""
import json
import logging
import re
from typing import Any, Optional

import requests

from app.config import settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base error for LLM failures."""


class LLMUnavailableError(LLMError):
    """Raised when the configured LLM provider/model cannot be reached."""


class LLMResponseError(LLMError):
    """Raised when the LLM returns something that is not valid JSON."""


def extract_json(text: str) -> Any:
    """Parse JSON from model output, tolerating markdown code fences or surrounding text."""
    if text is None:
        raise LLMResponseError("Empty LLM response")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Attempt to isolate the first JSON object in the text
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            pass
    raise LLMResponseError(f"LLM response was not valid JSON: {text[:300]}")


class OllamaClient:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, timeout: Optional[float] = None):
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.timeout = timeout or settings.llm_timeout

    def check_availability(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "provider": "ollama",
            "base_url": self.base_url,
            "model": self.model,
            "available": False,
            "model_installed": False,
            "models": [],
            "error": None,
        }
        session = requests.Session()
        session.trust_env = False  # local Ollama; ignore system proxy settings
        try:
            response = session.get(f"{self.base_url}/api/tags", timeout=3)
            response.raise_for_status()
            models = [m.get("name", "") for m in response.json().get("models", [])]
            result["available"] = True
            result["models"] = models
            # Ollama reports names like "qwen2.5:3b"; also accept implicit ":latest"
            result["model_installed"] = any(
                m == self.model or m == f"{self.model}:latest" for m in models
            )
            if not result["model_installed"]:
                result["error"] = (
                    f"Ollama is running but model '{self.model}' is not installed. "
                    f"Run: ollama pull {self.model}"
                )
        except requests.RequestException as exc:
            result["error"] = f"Ollama is not reachable at {self.base_url}: {exc}"
        return result

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        }
        session = requests.Session()
        session.trust_env = False  # local Ollama; ignore system proxy settings
        try:
            response = session.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            if response.status_code == 404:
                raise LLMUnavailableError(
                    f"Model '{self.model}' was not found in Ollama. Run: ollama pull {self.model}"
                )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise LLMUnavailableError(f"Could not reach Ollama at {self.base_url}: {exc}") from exc

        try:
            content = response.json()["message"]["content"]
        except (KeyError, ValueError, TypeError) as exc:
            raise LLMResponseError(f"Unexpected Ollama response format: {exc}") from exc

        logger.debug("Raw LLM output: %s", content)
        parsed = extract_json(content)
        if not isinstance(parsed, dict):
            raise LLMResponseError(f"LLM output must be a JSON object, got {type(parsed).__name__}")
        return parsed


def get_llm_client() -> OllamaClient:
    provider = settings.llm_provider
    if provider == "ollama":
        return OllamaClient()
    raise LLMUnavailableError(
        f"Unsupported LLM_PROVIDER '{provider}'. Supported providers: ollama"
    )


def check_llm_availability() -> dict[str, Any]:
    try:
        client = get_llm_client()
        status = client.check_availability()
        status["query_available"] = bool(status.get("available") and status.get("model_installed"))
        return status
    except LLMError as exc:
        return {
            "provider": settings.llm_provider,
            "model": settings.ollama_model,
            "available": False,
            "model_installed": False,
            "query_available": False,
            "error": str(exc),
        }
