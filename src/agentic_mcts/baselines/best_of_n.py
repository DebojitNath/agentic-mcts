"""Best-of-N baseline solver (compute-matched against MCTS)."""

from __future__ import annotations

from agentic_mcts.baselines import SolveResult
from agentic_mcts.baselines.react_greedy import solve as react_solve
from agentic_mcts.core.budget import Budget
from agentic_mcts.llm.base import LLMClient
from agentic_mcts.tasks.base import Task


async def solve(
    task: Task,
    llm: LLMClient,
    budget: Budget,
    *,
    n: int | None = None,
    temperature: float = 0.8,
    max_tokens: int = 256,
    timeout_s: float = 30.0,
) -> SolveResult:
    """Run up to ``n`` independent trajectories (or until ``budget`` is exhausted).

    Returns the first verified trajectory if any succeeds, otherwise the last attempt.
    """
    max_samples = n if n is not None else budget.max_llm_calls
    best_result = SolveResult(
        best_state=task.initial_state(),
        steps=(),
        verified=False,
        llm_calls=budget.llm_calls,
        total_tokens=budget.total_tokens,
        stop_reason="budget_exhausted",
    )

    for sample_id in range(max_samples):
        if budget.exhausted():
            break
        candidate = await react_solve(
            task,
            llm,
            budget,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            sample_id=sample_id,
        )
        best_result = candidate
        if candidate.verified:
            return candidate

    return SolveResult(
        best_state=best_result.best_state,
        steps=best_result.steps,
        verified=best_result.verified,
        llm_calls=budget.llm_calls,
        total_tokens=budget.total_tokens,
        stop_reason=budget.check_stop_reason() or best_result.stop_reason,
    )
