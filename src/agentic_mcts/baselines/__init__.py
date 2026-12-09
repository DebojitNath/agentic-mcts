"""Compute-matched baseline solvers and shared result type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentic_mcts.tasks.base import Task


@dataclass(frozen=True, slots=True)
class SolveResult:
    """Unified output returned by baseline solvers and benchmarked MCTS runs."""

    best_state: Any
    steps: tuple[str, ...]
    verified: bool
    llm_calls: int
    total_tokens: int
    stop_reason: str


def apply_action_sequence(task: Task, actions: list[str]) -> tuple[Any, tuple[str, ...]]:
    """Apply a sequence of action strings from ``task.initial_state()`` until invalid/terminal."""
    state = task.initial_state()
    applied: list[str] = []
    for action in actions:
        if task.is_terminal(state):
            break
        nxt = task.apply(state, action)
        if nxt is None:
            break
        state = nxt
        applied.append(action)
    return state, tuple(applied)
