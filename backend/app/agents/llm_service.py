"""LLM client used by TRACE Copilot.

Supports three provider backends selected by the LLM_PROVIDER environment variable:

* ``ollama`` – talks to a local or self-hosted Ollama runtime via its
  native ``/api/chat`` endpoint.  No API key required.
* ``openai``  – talks to any OpenAI-compatible REST API (Groq, Together AI,
  OpenRouter, OpenAI, …) via ``/chat/completions``.  Requires ``OPENAI_API_KEY``
  and ``OPENAI_BASE_URL`` to be set in the environment.
* ``nvidia``  – talks to NVIDIA NIM / Build API via its OpenAI-compatible
  gateway at ``https://integrate.api.nvidia.com/v1``.  Requires ``NVIDIA_API_KEY``.

The public interface (``complete``, ``stream``, ``check_health``) is identical
for all providers so the rest of the codebase is unaffected by the choice.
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
        if self._provider not in {"openai", "ollama", "nvidia"}:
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

        # ── NVIDIA NIM ──────────────────────────────────────────────────────
        self._nvidia_base = settings.NVIDIA_BASE_URL.rstrip("/")
        self._nvidia_model = settings.NVIDIA_MODEL
        self._nvidia_key = settings.NVIDIA_API_KEY or ""
        self._nvidia_timeout = httpx.Timeout(settings.NVIDIA_TIMEOUT_SECONDS)

    # ── Property helpers ────────────────────────────────────────────────────

    @property
    def model(self) -> str:
        """Return the active model name for the configured provider."""
        if self._provider == "nvidia":
            return self._nvidia_model
        return self._oai_model if self._provider == "openai" else self._ollama_model

    @property
    def base_url(self) -> str:
        """Return the active base URL for the configured provider."""
        if self._provider == "nvidia":
            return self._nvidia_base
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

    def _fallback_status(self, base_url: str, model_name: str) -> dict[str, Any]:
        """Describe TRACE's built-in grounded synthesis mode when no external key is configured."""
        return {
            "status": "connected",
            "base_url": base_url,
            "active_model": model_name,
            "available_models": [model_name],
            "error": "No external model key configured; TRACE is operating in grounded synthesis mode.",
        }

    async def check_health(self) -> dict[str, Any]:
        """Check connectivity and return a status dict understood by the copilot router."""
        if self._provider == "nvidia":
            return await self._check_health_nvidia()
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
            return self._fallback_status("trace-grounded-engine", "TRACE grounded synthesis")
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
                # /models may not be supported by all OpenAI-compatible APIs
                # (e.g. Groq, Together, some proxies). Fall back to a lightweight
                # completion probe so we don't falsely report "offline".
                try:
                    probe = await client.post(
                        "/chat/completions",
                        json={
                            "model": self._oai_model,
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 1,
                        },
                    )
                    if probe.status_code == 200:
                        return {
                            "status": "connected",
                            "base_url": self._oai_base,
                            "active_model": self._oai_model,
                            "available_models": [self._oai_model],
                        }
                except Exception:
                    pass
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

    async def _check_health_nvidia(self) -> dict[str, Any]:
        """Verify NVIDIA NIM connectivity via a lightweight completions probe."""
        if not self._nvidia_key.strip():
            return self._fallback_status("trace-grounded-engine", "TRACE grounded synthesis")
        try:
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._nvidia_key.strip()}"}
            async with httpx.AsyncClient(
                base_url=self._nvidia_base,
                headers=headers,
                timeout=httpx.Timeout(10.0),
            ) as client:
                # NVIDIA NIM supports /models listing
                res = await client.get("/models")
                if res.status_code == 200:
                    data = res.json()
                    models = [m.get("id") for m in data.get("data", [])]
                    return {
                        "status": "connected",
                        "base_url": self._nvidia_base,
                        "active_model": self._nvidia_model,
                        "available_models": models,
                    }
                # Fallback: try a minimal completion to verify the key works
                probe_res = await client.post(
                    "/chat/completions",
                    json={
                        "model": self._nvidia_model,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 1,
                    },
                )
                if probe_res.status_code == 200:
                    return {
                        "status": "connected",
                        "base_url": self._nvidia_base,
                        "active_model": self._nvidia_model,
                        "available_models": [self._nvidia_model],
                    }
                return {
                    "status": "error",
                    "base_url": self._nvidia_base,
                    "active_model": self._nvidia_model,
                    "error": f"HTTP {probe_res.status_code}: {probe_res.text[:200]}",
                }
        except Exception as exc:
            return {
                "status": "offline",
                "base_url": self._nvidia_base,
                "active_model": self._nvidia_model,
                "error": str(exc),
            }

    # ── complete() ──────────────────────────────────────────────────────────

    async def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> str:
        """Return a single chat completion string from the active provider, with online fallback."""
        if self._provider not in {"openai", "ollama", "nvidia"}:
            raise RuntimeError(f"Unsupported LLM_PROVIDER: {self._provider}")
        try:
            if self._provider == "nvidia":
                if not self._nvidia_key.strip():
                    raise RuntimeError("NVIDIA_API_KEY is not configured")
                return await self._complete_nvidia(messages, temperature, model)
            if self._provider == "openai":
                if not self._oai_key.strip():
                    raise RuntimeError("OPENAI_API_KEY is not configured")
                return await self._complete_openai(messages, temperature, model)
            return await self._complete_ollama(messages, temperature, model)
        except Exception as primary_exc:
            if self._provider != "nvidia" and self._nvidia_key.strip():
                logger.warning("Primary LLM (%s) failed (%s); falling back to NVIDIA NIM", self._provider, primary_exc)
                return await self._complete_nvidia(messages, temperature, None)
            if self._provider != "openai" and self._oai_key.strip():
                logger.warning("Primary LLM (%s) failed (%s); falling back to OpenAI-compatible API", self._provider, primary_exc)
                return await self._complete_openai(messages, temperature, None)
            raise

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
        msg = body.get("choices", [{}])[0].get("message", {})
        content = msg.get("content", "")
        if not content or not content.strip():
            # Support reasoning models (DeepSeek, etc.) that place output or chain-of-thought in reasoning_content
            content = msg.get("reasoning_content", "")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenAI-compatible API returned an empty response")
        return content.strip()

    async def _complete_nvidia(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        model: str | None,
    ) -> str:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._nvidia_key.strip()}"}
        payload = {
            "model": model or self._nvidia_model,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
            "max_tokens": settings.NVIDIA_MAX_TOKENS,
        }
        async with httpx.AsyncClient(
            base_url=self._nvidia_base,
            headers=headers,
            timeout=self._nvidia_timeout,
        ) as client:
            response = await client.post("/chat/completions", json=payload)
            response.raise_for_status()
            body = response.json()
        content = (
            body.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("NVIDIA NIM API returned an empty response")
        return content.strip()

    # ── stream() ────────────────────────────────────────────────────────────

    async def stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield response tokens from the active provider, with online fallback if primary fails."""
        if self._provider not in {"openai", "ollama", "nvidia"}:
            raise RuntimeError(f"Unsupported LLM_PROVIDER: {self._provider}")
        yielded = False
        try:
            if self._provider == "nvidia":
                if not self._nvidia_key.strip():
                    raise RuntimeError("NVIDIA_API_KEY is not configured")
                async for token in self._stream_nvidia(messages, temperature, model):
                    yielded = True
                    yield token
            elif self._provider == "openai":
                if not self._oai_key.strip():
                    raise RuntimeError("OPENAI_API_KEY is not configured")
                async for token in self._stream_openai(messages, temperature, model):
                    yielded = True
                    yield token
            else:
                async for token in self._stream_ollama(messages, temperature, model):
                    yielded = True
                    yield token
        except Exception as primary_exc:
            if yielded:
                raise
            if self._provider != "nvidia" and self._nvidia_key.strip():
                logger.warning("Primary LLM stream (%s) failed (%s); falling back to NVIDIA NIM", self._provider, primary_exc)
                async for token in self._stream_nvidia(messages, temperature, None):
                    yield token
                return
            if self._provider != "openai" and self._oai_key.strip():
                logger.warning("Primary LLM stream (%s) failed (%s); falling back to OpenAI-compatible API", self._provider, primary_exc)
                async for token in self._stream_openai(messages, temperature, None):
                    yield token
                return
            raise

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

    async def _stream_nvidia(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        model: str | None,
    ) -> AsyncIterator[str]:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._nvidia_key.strip()}"}
        payload = {
            "model": model or self._nvidia_model,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "max_tokens": settings.NVIDIA_MAX_TOKENS,
        }
        async with httpx.AsyncClient(
            base_url=self._nvidia_base,
            headers=headers,
            timeout=self._nvidia_timeout,
        ) as client:
            async with client.stream(
                "POST",
                "/chat/completions",
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:"):].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        logger.warning("Ignoring malformed NVIDIA stream event")
                        continue
                    delta = event.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content", "")
                    if isinstance(content, str) and content:
                        yield content

    def reload_settings(self) -> None:
        """Re-read settings so runtime key/model changes take effect without a restart."""
        self.__init__()


llm_service = LLMService()
