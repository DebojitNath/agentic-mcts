"""LLMClient protocol, LLMResponse, and error hierarchy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from agentic_mcts.tasks.base import Message


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized response returned by any LLMClient implementation."""

    text: str
    input_tokens: int
    output_tokens: int
    cached: bool
    latency_s: float


class LLMError(Exception):
    """Base exception for all LLM client failures."""


class LLMTimeout(LLMError):
    """Raised when an LLM request exceeds its per-call timeout."""


class LLMRateLimit(LLMError):
    """Raised when the provider rejects a request due to rate limiting (HTTP 429)."""


class LLMBadResponse(LLMError):
    """Raised when the provider returns malformed or unexpected HTTP/JSON data."""


class LLMClient(Protocol):
    """Provider-agnostic async interface for chat completions."""

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        sample_id: int = 0,
    ) -> LLMResponse:
        """Send chat messages and return a normalized LLMResponse."""
        ...
