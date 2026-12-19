"""Async HTTP client for local Ollama inference (no external AI APIs)."""

import json
import logging
from typing import Any, AsyncIterator, Dict, List

import httpx

from app.core.exceptions import LLMServiceError

logger = logging.getLogger(__name__)


class OllamaClient:
    """Communicates exclusively with a local Ollama server over HTTP."""

    def __init__(self, *, base_url: str, model: str, timeout_seconds: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def check_health(self) -> Dict[str, Any]:
        """Check Ollama reachability and whether the configured model is available locally."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                payload = resp.json()
                models = [m.get("name", "") for m in payload.get("models", [])]
                target_prefix = self.model.split(":")[0]
                available = any(
                    m == self.model or m == f"{self.model}:latest" or m.split(":")[0] == target_prefix
                    for m in models
                )
                return {
                    "reachable": True,
                    "base_url": self.base_url,
                    "configured_model": self.model,
                    "model_available": available,
                    "installed_models": models,
                }
        except Exception as exc:
            return {
                "reachable": False,
                "base_url": self.base_url,
                "configured_model": self.model,
                "model_available": False,
                "installed_models": [],
                "error": str(exc),
            }

    async def ensure_ready(self) -> Dict[str, Any]:
        """Require both a reachable local Ollama server and the configured model."""
        health = await self.check_health()
        if not health.get("reachable"):
            raise LLMServiceError(
                f"Cannot connect to local Ollama server at {self.base_url}. Ensure Ollama is running."
            )
        if not health.get("model_available"):
            raise LLMServiceError(
                f"Ollama model '{self.model}' is not installed. Run: ollama pull {self.model}"
            )
        return health

    async def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
    ) -> str:
        """Execute non-streaming chat completion against local Ollama."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_p": top_p,
                "repeat_penalty": repeat_penalty,
            },
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                if resp.status_code == 404:
                    raise LLMServiceError(
                        f"Ollama model '{self.model}' was not found locally. Run: ollama pull {self.model}"
                    )
                resp.raise_for_status()
                data = resp.json()
                content = data.get("message", {}).get("content", "")
                if not content:
                    raise LLMServiceError("Ollama returned an empty response.")
                return content.strip()
        except LLMServiceError:
            raise
        except httpx.ConnectError as exc:
            raise LLMServiceError(
                f"Cannot connect to local Ollama server at {self.base_url}. Ensure Ollama is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMServiceError(
                f"Local Ollama generation timed out after {self.timeout_seconds}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMServiceError(f"Ollama HTTP error: {exc}") from exc

    async def stream_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
    ) -> AsyncIterator[str]:
        """Stream response tokens from local Ollama /api/chat."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_p": top_p,
                "repeat_penalty": repeat_penalty,
            },
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                    if resp.status_code == 404:
                        raise LLMServiceError(
                            f"Ollama model '{self.model}' was not found locally. Run: ollama pull {self.model}"
                        )
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        delta = chunk.get("message", {}).get("content", "")
                        if delta:
                            yield delta
                        if chunk.get("done"):
                            break
        except LLMServiceError:
            raise
        except httpx.ConnectError as exc:
            raise LLMServiceError(
                f"Cannot connect to local Ollama server at {self.base_url}. Ensure Ollama is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMServiceError(
                f"Local Ollama streaming timed out after {self.timeout_seconds}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMServiceError(f"Ollama streaming error: {exc}") from exc
