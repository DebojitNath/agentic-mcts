"""Zero-shot single-call baseline solver."""

from __future__ import annotations

from agentic_mcts.baselines import SolveResult, apply_action_sequence
from agentic_mcts.core.budget import Budget
from agentic_mcts.llm.base import LLMClient, LLMError
from agentic_mcts.tasks.base import Message, Task


def _zero_shot_messages(task: Task) -> list[Message]:
    state_str = task.render(task.initial_state())
    return [
        {
            "role": "system",
            "content": (
                f"Solve the {task.name} task in at most {task.max_depth} steps. "
                "Output ONLY a JSON array of action strings."
            ),
        },
        {
            "role": "user",
            "content": f"Initial state: {state_str}\nOutput ONLY the JSON array of steps.",
        },
    ]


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
    """Attempt to solve ``task`` in a single zero-shot LLM call."""
    initial = task.initial_state()
    if not budget.reserve_llm_call():
        return SolveResult(
            best_state=initial,
            steps=(),
            verified=False,
            llm_calls=budget.llm_calls,
            total_tokens=budget.total_tokens,
            stop_reason=budget.check_stop_reason() or "budget_exhausted",
        )

    try:
        resp = await llm.complete(
            _zero_shot_messages(task),
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            sample_id=sample_id,
        )
    except LLMError:
        return SolveResult(
            best_state=initial,
            steps=(),
            verified=False,
            llm_calls=budget.llm_calls,
            total_tokens=budget.total_tokens,
            stop_reason="llm_error",
        )

    budget.record_tokens(resp.input_tokens + resp.output_tokens)
    actions = task.parse_actions(resp.text)
    final_state, applied = apply_action_sequence(task, actions)
    v_det = task.deterministic_value(final_state)
    verified = task.is_terminal(final_state) and v_det == 1.0
    return SolveResult(
        best_state=final_state,
        steps=applied,
        verified=verified,
        llm_calls=budget.llm_calls,
        total_tokens=budget.total_tokens,
        stop_reason="solved" if verified else "completed",
    )
