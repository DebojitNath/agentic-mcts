"""Task protocol and shared state/message types."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any, Protocol

Message = dict[str, str]
State = Hashable


class Task(Protocol):
    """Domain interface implemented by each planning task (Game of 24, HumanEval, etc.)."""

    name: str
    max_depth: int

    def initial_state(self) -> Any:
        """Return the immutable, hashable starting state."""
        ...

    def is_terminal(self, state: Any) -> bool:
        """Return True if no further actions can be taken from ``state``."""
        ...

    def apply(self, state: Any, action: str) -> Any | None:
        """Apply ``action`` to ``state``, returning a new state or None if illegal."""
        ...

    def propose_messages(self, state: Any, k: int) -> list[Message]:
        """Build chat messages asking the policy LLM for ``k`` candidate actions."""
        ...

    def parse_actions(self, raw: str) -> list[str]:
        """Parse raw policy LLM output into candidate action strings."""
        ...

    def critic_messages(self, state: Any) -> list[Message]:
        """Build chat messages asking the critic LLM to score ``state`` in [0, 1]."""
        ...

    def deterministic_value(self, state: Any) -> float | None:
        """Return deterministic verifier score in [0, 1], or None if unavailable."""
        ...

    def final_check(self, state: Any) -> bool:
        """Official end-of-run correctness check (never called during search)."""
        ...

    def render(self, state: Any) -> str:
        """Human-readable representation of ``state`` for traces and logs."""
        ...
