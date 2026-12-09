"""Greedy ReAct linear-loop baseline solver (no backtracking)."""

from __future__ import annotations

from agentic_mcts.baselines import SolveResult
from agentic_mcts.core.budget import Budget
from agentic_mcts.llm.base import LLMClient, LLMError
from agentic_mcts.tasks.base import Task


async def solve(
    task: Task,
    llm: LLMClient,
    budget: Budget,
    *,
    temperature: float = 0.0,
    max_tokens: int = 256,
    timeout_s: float = 30.0,
    sample_id: int = 0,
) -> SolveResult:
    """Greedily pick the first valid proposed action at each step without backtracking."""
    state = task.initial_state()
    steps: list[str] = []
    stop_reason = "completed"

    for _ in range(task.max_depth):
        if task.is_terminal(state):
            break
        if not budget.reserve_llm_call():
            stop_reason = budget.check_stop_reason() or "budget_exhausted"
            break
        try:
            resp = await llm.complete(
                task.propose_messages(state, 1),
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                sample_id=sample_id,
            )
        except LLMError:
            stop_reason = "llm_error"
            break

        budget.record_tokens(resp.input_tokens + resp.output_tokens)
        actions = task.parse_actions(resp.text)
        chosen_state = None
        chosen_action = None
        for action in actions:
            nxt = task.apply(state, action)
            if nxt is not None:
                chosen_state = nxt
                chosen_action = action
                break
        if chosen_state is None or chosen_action is None:
            stop_reason = "no_valid_action"
            break
        state = chosen_state
        steps.append(chosen_action)

    v_det = task.deterministic_value(state)
    verified = task.is_terminal(state) and v_det == 1.0
    if verified:
        stop_reason = "solved"
    return SolveResult(
        best_state=state,
        steps=tuple(steps),
        verified=verified,
        llm_calls=budget.llm_calls,
        total_tokens=budget.total_tokens,
        stop_reason=stop_reason,
    )
