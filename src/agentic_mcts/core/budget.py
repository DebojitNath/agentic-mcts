"""Hard execution budgets: iterations, LLM calls, tokens, and wall-clock time."""

from __future__ import annotations

import time
from collections.abc import Callable


class Budget:
    """Tracks and enforces hard search budgets.

    Uses reserve-then-call semantics for LLM calls so concurrent tasks cannot
    overshoot ``max_llm_calls`` or ``max_total_tokens``.
    """

    def __init__(
        self,
        *,
        max_iterations: int,
        max_llm_calls: int,
        max_total_tokens: int,
        wall_clock_timeout_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_iterations = max_iterations
        self.max_llm_calls = max_llm_calls
        self.max_total_tokens = max_total_tokens
        self.wall_clock_timeout_s = wall_clock_timeout_s
        self._clock = clock
        self._start_time = clock()

        self.iterations: int = 0
        self.llm_calls: int = 0
        self.total_tokens: int = 0
        self.stop_reason: str | None = None

    def elapsed_s(self) -> float:
        """Seconds elapsed since this Budget was created."""
        return self._clock() - self._start_time

    def check_stop_reason(self) -> str | None:
        """Return the first triggered stop reason, or None if budget remains."""
        if self.stop_reason is not None:
            return self.stop_reason
        if self.elapsed_s() >= self.wall_clock_timeout_s:
            self.stop_reason = "wall_clock_timeout"
        elif self.iterations >= self.max_iterations:
            self.stop_reason = "max_iterations"
        elif self.llm_calls >= self.max_llm_calls:
            self.stop_reason = "max_llm_calls"
        elif self.total_tokens >= self.max_total_tokens:
            self.stop_reason = "max_total_tokens"
        return self.stop_reason

    def exhausted(self) -> bool:
        """Return True if any hard budget limit has been reached."""
        return self.check_stop_reason() is not None

    def try_start_iteration(self) -> bool:
        """Reserve one iteration if budget remains; return False otherwise."""
        if self.exhausted():
            return False
        self.iterations += 1
        return True

    def reserve_llm_call(self) -> bool:
        """Reserve one LLM call before dispatching it; return False if budget is exhausted."""
        if self.elapsed_s() >= self.wall_clock_timeout_s:
            self.stop_reason = "wall_clock_timeout"
            return False
        if self.llm_calls >= self.max_llm_calls:
            self.stop_reason = "max_llm_calls"
            return False
        if self.total_tokens >= self.max_total_tokens:
            self.stop_reason = "max_total_tokens"
            return False
        self.llm_calls += 1
        return True

    def record_tokens(self, tokens: int) -> None:
        """Add observed input+output tokens to the running total."""
        if tokens < 0:
            raise ValueError(f"tokens must be >= 0, got {tokens}")
        self.total_tokens += tokens
        if self.total_tokens >= self.max_total_tokens and self.stop_reason is None:
            self.stop_reason = "max_total_tokens"
