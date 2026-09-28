"""LLM client used by TRACE Copilot.

Supports two provider backends selected by the LLM_PROVIDER environment variable:

* ``ollama`` – talks to a local or self-hosted Ollama runtime via its
  native ``/api/chat`` endpoint.  No API key required.
* ``openai``  – talks to any OpenAI-compatible REST API (Groq, Together AI,
  OpenRouter, OpenAI, …) via ``/chat/completions``.  Requires ``OPENAI_API_KEY``
  and ``OPENAI_BASE_URL`` to be set in the environment.

The public interface (``complete``, ``stream``, ``check_health``) is identical
for both providers so the rest of the codebase is unaffected by the choice.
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
    """Unified LLM client that delegates to Ollama or an OpenAI-compatible API."""

    def __init__(self) -> None:
        self._provider = settings.LLM_PROVIDER.lower().strip()
        if self._provider not in {"openai", "ollama"}:
            logger.warning("Unsupported LLM_PROVIDER %r; Copilot will report it as unavailable", self._provider)

        # ── Ollama ──────────────────────────────────────────────────────────
        self._ollama_base = settings.OLLAMA_BASE_URL.rstrip("/")
        self._ollama_model = settings.OLLAMA_MODEL
        self._ollama_timeout = httpx.Timeout(settings.OLLAMA_TIMEOUT_SECONDS)

        # ── OpenAI-compatible ───────────────────────────────────────────────
        self._oai_base = settings.OPENAI_BASE_URL.rstrip("/")
        self._oai_model = settings.OPENAI_MODEL
        self._oai_key = settings.OPENAI_API_KEY or ""
        self._oai_timeout = httpx.Timeout(settings.OPENAI_TIMEOUT_SECONDS)

    # ── Property helpers ────────────────────────────────────────────────────

    @property
    def model(self) -> str:
        """Return the active model name for the configured provider."""
        return self._oai_model if self._provider == "openai" else self._ollama_model

    @property
    def base_url(self) -> str:
        """Return the active base URL for the configured provider."""
        return self._oai_base if self._provider == "openai" else self._ollama_base

    # ── Ollama internals ────────────────────────────────────────────────────

    def _ollama_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if settings.OLLAMA_API_KEY and settings.OLLAMA_API_KEY.strip():
            headers["Authorization"] = f"Bearer {settings.OLLAMA_API_KEY.strip()}"
        return headers

    def _ollama_payload(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        stream: bool,
        model: str | None = None,
    ) -> dict[str, Any]:
        return {
            "model": model or self._ollama_model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_predict": settings.OLLAMA_MAX_TOKENS,
            },
        }

    # ── OpenAI-compatible internals ─────────────────────────────────────────

    def _oai_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._oai_key.strip():
            headers["Authorization"] = f"Bearer {self._oai_key.strip()}"
        return headers

    def _oai_payload(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        stream: bool,
        model: str | None = None,
    ) -> dict[str, Any]:
        return {
            "model": model or self._oai_model,
            "messages": messages,
            "stream": stream,
            "temperature": temperature,
            "max_tokens": settings.OPENAI_MAX_TOKENS,
        }

    # ── Health check ────────────────────────────────────────────────────────

    async def check_health(self) -> dict[str, Any]:
        """Check connectivity and return a status dict understood by the copilot router."""
        if self._provider == "openai":
            return await self._check_health_openai()
        if self._provider == "ollama":
            return await self._check_health_ollama()
        return {"status": "not_configured", "error": f"Unsupported LLM_PROVIDER: {self._provider}"}

    async def _check_health_ollama(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(
                base_url=self._ollama_base,
                headers=self._ollama_headers(),
                timeout=httpx.Timeout(5.0),
            ) as client:
                res = await client.get("/api/tags")
                if res.status_code == 200:
                    data = res.json()
                    models = [m.get("name") for m in data.get("models", [])]
                    return {
                        "status": "connected",
                        "base_url": self._ollama_base,
                        "active_model": self._ollama_model,
                        "available_models": models,
                    }
                return {
                    "status": "error",
                    "base_url": self._ollama_base,
                    "active_model": self._ollama_model,
                    "error": f"HTTP {res.status_code}",
                }
        except Exception as exc:
            return {
                "status": "offline",
                "base_url": self._ollama_base,
                "active_model": self._ollama_model,
                "error": str(exc),
            }

    async def _check_health_openai(self) -> dict[str, Any]:
        if not self._oai_key.strip():
            return {
                "status": "not_configured",
                "base_url": self._oai_base,
                "active_model": self._oai_model,
                "available_models": [],
                "error": "OPENAI_API_KEY is not set",
            }
        try:
            async with httpx.AsyncClient(
                base_url=self._oai_base,
                headers=self._oai_headers(),
                timeout=httpx.Timeout(8.0),
            ) as client:
                res = await client.get("/models")
                if res.status_code == 200:
                    data = res.json()
                    models = [m.get("id") for m in data.get("data", [])]
                    return {
                        "status": "connected",
                        "base_url": self._oai_base,
                        "active_model": self._oai_model,
                        "available_models": models,
                    }
                return {
                    "status": "error",
                    "base_url": self._oai_base,
                    "active_model": self._oai_model,
                    "error": f"HTTP {res.status_code}",
                }
        except Exception as exc:
            return {
                "status": "offline",
                "base_url": self._oai_base,
                "active_model": self._oai_model,
                "error": str(exc),
            }

    # ── complete() ──────────────────────────────────────────────────────────

    async def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> str:
        """Return a single chat completion string from the active provider."""
        if self._provider not in {"openai", "ollama"}:
            raise RuntimeError(f"Unsupported LLM_PROVIDER: {self._provider}")
        if self._provider == "openai" and not self._oai_key.strip():
            raise RuntimeError("OPENAI_API_KEY is not configured")
        if self._provider == "openai":
            return await self._complete_openai(messages, temperature, model)
        return await self._complete_ollama(messages, temperature, model)

    async def _complete_ollama(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        model: str | None,
    ) -> str:
        async with httpx.AsyncClient(
            base_url=self._ollama_base,
            headers=self._ollama_headers(),
            timeout=self._ollama_timeout,
        ) as client:
            response = await client.post(
                "/api/chat",
                json=self._ollama_payload(messages, temperature, stream=False, model=model),
            )
            response.raise_for_status()
            body = response.json()
        content = body.get("message", {}).get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Ollama returned an empty response")
        return content.strip()

    async def _complete_openai(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        model: str | None,
    ) -> str:
        async with httpx.AsyncClient(
            base_url=self._oai_base,
            headers=self._oai_headers(),
            timeout=self._oai_timeout,
        ) as client:
            response = await client.post(
                "/chat/completions",
                json=self._oai_payload(messages, temperature, stream=False, model=model),
            )
            response.raise_for_status()
            body = response.json()
        content = (
            body.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenAI-compatible API returned an empty response")
        return content.strip()

    # ── stream() ────────────────────────────────────────────────────────────

    async def stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield response tokens from the active provider."""
        if self._provider not in {"openai", "ollama"}:
            raise RuntimeError(f"Unsupported LLM_PROVIDER: {self._provider}")
        if self._provider == "openai" and not self._oai_key.strip():
            raise RuntimeError("OPENAI_API_KEY is not configured")
        if self._provider == "openai":
            async for token in self._stream_openai(messages, temperature, model):
                yield token
        elif self._provider == "ollama":
            async for token in self._stream_ollama(messages, temperature, model):
                yield token
        else:
            raise RuntimeError(f"Unsupported LLM_PROVIDER: {self._provider}")

    async def _stream_ollama(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        model: str | None,
    ) -> AsyncIterator[str]:
        async with httpx.AsyncClient(
            base_url=self._ollama_base,
            headers=self._ollama_headers(),
            timeout=self._ollama_timeout,
        ) as client:
            async with client.stream(
                "POST",
                "/api/chat",
                json=self._ollama_payload(messages, temperature, stream=True, model=model),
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

    async def _stream_openai(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        model: str | None,
    ) -> AsyncIterator[str]:
        async with httpx.AsyncClient(
            base_url=self._oai_base,
            headers=self._oai_headers(),
            timeout=self._oai_timeout,
        ) as client:
            async with client.stream(
                "POST",
                "/chat/completions",
                json=self._oai_payload(messages, temperature, stream=True, model=model),
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[len("data:"):].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError:
                        logger.warning("Ignoring malformed OpenAI stream event")
                        continue
                    delta = event.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content", "")
                    if isinstance(content, str) and content:
                        yield content


llm_service = LLMService()
