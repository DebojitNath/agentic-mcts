"""Chain-of-thought (CoT) single-call baseline solver."""

from __future__ import annotations

import json

from agentic_mcts.baselines import SolveResult, apply_action_sequence
from agentic_mcts.core.budget import Budget
from agentic_mcts.llm.base import LLMClient, LLMError
from agentic_mcts.tasks.base import Message, Task


def _cot_messages(task: Task) -> list[Message]:
    state_str = task.render(task.initial_state())
    return [
        {
            "role": "system",
            "content": (
                f"Solve the {task.name} task in at most {task.max_depth} steps. "
                "Think step by step, then end with a JSON object "
                '{"steps": ["step1", ...]} on the final line.'
            ),
        },
        {
            "role": "user",
            "content": f"Initial state: {state_str}\nShow your reasoning, then output the JSON.",
        },
    ]


def _parse_cot_steps(task: Task, raw: str) -> list[str]:
    # Try direct JSON array/object first, then look for a JSON object/array on trailing lines.
    direct = task.parse_actions(raw)
    if direct:
        return direct
    for line in reversed(raw.strip().splitlines()):
        candidate = line.strip()
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("steps"), list):
            steps = data["steps"]
            if all(isinstance(s, str) for s in steps):
                return [s.strip() for s in steps if s.strip()]
        if isinstance(data, list) and all(isinstance(s, str) for s in data):
            return [s.strip() for s in data if s.strip()]
    return []


async def solve(
    task: Task,
    llm: LLMClient,
    budget: Budget,
    *,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout_s: float = 30.0,
    sample_id: int = 0,
) -> SolveResult:
    """Attempt to solve ``task`` with a single chain-of-thought LLM call."""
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
            _cot_messages(task),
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
    actions = _parse_cot_steps(task, resp.text)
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
