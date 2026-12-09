"""Async httpx client for OpenAI-compatible chat endpoints and retry wrapper."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from agentic_mcts.core.budget import Budget
from agentic_mcts.llm.base import (
    LLMBadResponse,
    LLMClient,
    LLMError,
    LLMRateLimit,
    LLMResponse,
    LLMTimeout,
)
from agentic_mcts.tasks.base import Message


class OpenAICompatClient:
    """Async ``LLMClient`` targeting any OpenAI-compatible ``/chat/completions`` API."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not model:
            raise ValueError("model must be a non-empty string")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._external_client = client
        self._client: httpx.AsyncClient | None = client

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient()
        return self._client

    async def aclose(self) -> None:
        """Close the underlying httpx client if owned by this instance."""
        if self._client is not None and self._external_client is None:
            await self._client.aclose()
            self._client = None

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        sample_id: int = 0,
    ) -> LLMResponse:
        """Send a chat completion request to ``{base_url}/chat/completions``."""
        del sample_id  # Used for cache-key differentiation; not sent to OpenAI-compat APIs.
        client = await self._get_client()
        url = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        t0 = time.monotonic()
        try:
            resp = await client.post(
                url,
                json=payload,
                headers=headers,
                timeout=httpx.Timeout(timeout_s),
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"Request timed out after {timeout_s}s: {exc}") from exc
        except httpx.RequestError as exc:
            raise LLMError(f"HTTP request failed: {exc}") from exc

        latency_s = time.monotonic() - t0
        if resp.status_code == 429:
            raise LLMRateLimit(f"Rate limited (HTTP 429): {resp.text[:200]}")
        if resp.status_code >= 400:
            raise LLMBadResponse(f"HTTP {resp.status_code}: {resp.text[:200]}")

        try:
            data = resp.json()
            choices = data["choices"]
            if not isinstance(choices, list) or not choices:
                raise KeyError("choices")
            text = choices[0]["message"]["content"]
            if not isinstance(text, str):
                raise TypeError("content is not a string")
            usage = data.get("usage") or {}
            input_tokens = int(usage.get("prompt_tokens", 0))
            output_tokens = int(usage.get("completion_tokens", 0))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMBadResponse(f"Malformed completion JSON: {exc}") from exc

        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached=False,
            latency_s=latency_s,
        )


class RetryingLLMClient:
    """Retry wrapper around an ``LLMClient`` with exponential backoff and seeded jitter."""

    def __init__(
        self,
        inner: LLMClient,
        *,
        max_attempts: int = 3,
        base_delay_s: float = 0.5,
        seed: int = 0,
        budget: Budget | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
        self._inner = inner
        self._max_attempts = max_attempts
        self._base_delay_s = base_delay_s
        self._rng = random.Random(seed)
        self._budget = budget
        self._sleep = sleep_fn

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        sample_id: int = 0,
    ) -> LLMResponse:
        """Call ``inner.complete``, retrying transient ``LLMError``s up to ``max_attempts``."""
        last_exc: LLMError | None = None
        for attempt in range(self._max_attempts):
            if attempt > 0:
                if self._budget is not None and not self._budget.reserve_llm_call():
                    assert last_exc is not None
                    raise last_exc
                delay = self._base_delay_s * (2 ** (attempt - 1)) + self._rng.uniform(
                    0.0, self._base_delay_s
                )
                await self._sleep(delay)
            try:
                return await self._inner.complete(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                    sample_id=sample_id,
                )
            except LLMError as exc:
                last_exc = exc
                if attempt + 1 >= self._max_attempts:
                    raise
        assert last_exc is not None
        raise last_exc
