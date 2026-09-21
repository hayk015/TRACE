"""Local Llama 3.1 client used by TRACE Copilot.

The service talks to Ollama's native HTTP API. No hosted model key is needed;
the model must be available in the local Ollama runtime configured in .env.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


class LLMService:
    def __init__(self) -> None:
        self.base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        self.model = settings.OLLAMA_MODEL
        self.timeout = httpx.Timeout(settings.OLLAMA_TIMEOUT_SECONDS)

    def _headers(self) -> dict[str, str]:
        headers = {}
        if settings.OLLAMA_API_KEY and settings.OLLAMA_API_KEY.strip():
            headers["Authorization"] = f"Bearer {settings.OLLAMA_API_KEY.strip()}"
        return headers

    def _payload(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        stream: bool,
        model: str | None = None,
    ) -> dict[str, Any]:
        return {
            "model": model or self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_predict": settings.OLLAMA_MAX_TOKENS,
            },
        }

    async def check_health(self) -> dict[str, Any]:
        """Check connection to Ollama and fetch available models."""
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                headers=self._headers(),
                timeout=httpx.Timeout(5.0),
            ) as client:
                res = await client.get("/api/tags")
                if res.status_code == 200:
                    data = res.json()
                    models = [m.get("name") for m in data.get("models", [])]
                    return {
                        "status": "connected",
                        "base_url": self.base_url,
                        "active_model": self.model,
                        "available_models": models,
                    }
                return {
                    "status": "error",
                    "base_url": self.base_url,
                    "active_model": self.model,
                    "error": f"HTTP {res.status_code}",
                }
        except Exception as exc:
            return {
                "status": "offline",
                "base_url": self.base_url,
                "active_model": self.model,
                "error": str(exc),
            }

    async def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> str:
        """Return one local chat completion from Ollama."""
        async with httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._headers(),
            timeout=self.timeout,
        ) as client:
            response = await client.post(
                "/api/chat",
                json=self._payload(messages, temperature, stream=False, model=model),
            )
            response.raise_for_status()
            body = response.json()
        content = body.get("message", {}).get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Ollama returned an empty response")
        return content.strip()

    async def stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield response tokens as Ollama emits newline-delimited JSON."""
        async with httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._headers(),
            timeout=self.timeout,
        ) as client:
            async with client.stream(
                "POST",
                "/api/chat",
                json=self._payload(messages, temperature, stream=True, model=model),
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        logger.warning("Ignoring malformed Ollama stream event")
                        continue
                    content = event.get("message", {}).get("content", "")
                    if isinstance(content, str) and content:
                        yield content
                    if event.get("done") is True:
                        break

llm_service = LLMService()
