"""Scripted MockLLMClient for offline deterministic testing."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from agentic_mcts.llm.base import LLMResponse
from agentic_mcts.tasks.base import Message

MockHandler = Callable[[list[Message], float, int, float, int], str | LLMResponse | Exception]


@dataclass(frozen=True, slots=True)
class RecordedCall:
    """Captured arguments for a single MockLLMClient.complete invocation."""

    messages: list[Message]
    temperature: float
    max_tokens: int
    timeout_s: float
    sample_id: int


class MockLLMClient:
    """Offline mock implementing ``LLMClient`` via a scripted queue or handler."""

    def __init__(
        self,
        responses: Sequence[str | LLMResponse | Exception] | None = None,
        *,
        handler: MockHandler | None = None,
        artificial_latency_s: float = 0.0,
    ) -> None:
        self._queue: deque[str | LLMResponse | Exception] = deque(responses or ())
        self._handler = handler
        self._artificial_latency_s = artificial_latency_s
        self.calls: list[RecordedCall] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        sample_id: int = 0,
    ) -> LLMResponse:
        """Return the next scripted response or invoke ``handler``."""
        self.calls.append(
            RecordedCall(
                messages=[dict(m) for m in messages],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                sample_id=sample_id,
            )
        )
        if self._artificial_latency_s > 0.0:
            await asyncio.sleep(self._artificial_latency_s)

        if self._handler is not None:
            result: Any = self._handler(messages, temperature, max_tokens, timeout_s, sample_id)
        elif self._queue:
            result = self._queue.popleft()
        else:
            raise RuntimeError("MockLLMClient exhausted: no scripted responses remaining")

        if isinstance(result, Exception):
            raise result
        if isinstance(result, LLMResponse):
            return result
        if isinstance(result, str):
            return LLMResponse(
                text=result,
                input_tokens=10,
                output_tokens=max(1, len(result.split())),
                cached=False,
                latency_s=self._artificial_latency_s,
            )
        raise TypeError(f"Unsupported mock result type: {type(result)!r}")
