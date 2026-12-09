"""Tests for compute-matched baseline solvers (zero_shot, cot, react_greedy, best_of_n)."""

from __future__ import annotations

import json

from agentic_mcts.baselines import best_of_n, cot, react_greedy, zero_shot
from agentic_mcts.core.budget import Budget
from agentic_mcts.llm.mock import MockLLMClient
from agentic_mcts.tasks.base import Message
from agentic_mcts.tasks.game24 import Game24Task


def _budget(max_calls: int = 10) -> Budget:
    return Budget(
        max_iterations=10,
        max_llm_calls=max_calls,
        max_total_tokens=10_000,
        wall_clock_timeout_s=60.0,
        clock=lambda: 0.0,
    )


async def test_zero_shot_solves_and_accounts_budget() -> None:
    task = Game24Task((1, 2, 3, 4))
    llm = MockLLMClient(responses=[json.dumps(["1 + 2 = 3", "3 + 3 = 6", "4 * 6 = 24"])])
    budget = _budget(5)

    res = await zero_shot.solve(task, llm, budget)
    assert res.verified is True
    assert res.llm_calls == 1
    assert budget.llm_calls == 1
    assert task.final_check(res.best_state) is True


async def test_cot_parses_trailing_json_steps() -> None:
    task = Game24Task((1, 2, 3, 4))
    reply = (
        'First 1+2=3, then 3+3=6, then 4*6=24.\n{"steps": ["1 + 2 = 3", "3 + 3 = 6", "4 * 6 = 24"]}'
    )
    llm = MockLLMClient(responses=[reply])
    budget = _budget(5)

    res = await cot.solve(task, llm, budget)
    assert res.verified is True
    assert res.llm_calls == 1
    assert task.final_check(res.best_state) is True


async def test_react_greedy_steps_and_stops_on_invalid_action() -> None:
    task = Game24Task((1, 2, 3, 4))
    llm = MockLLMClient(
        responses=[
            json.dumps(["1 + 2 = 3"]),
            json.dumps(["9 + 9 = 18"]),  # illegal
        ]
    )
    budget = _budget(5)

    res = await react_greedy.solve(task, llm, budget)
    assert res.verified is False
    assert res.steps == ("1 + 2 = 3",)
    assert res.llm_calls == 2
    assert res.stop_reason == "no_valid_action"


async def test_best_of_n_picks_winning_sample_within_budget() -> None:
    task = Game24Task((1, 2, 3, 4))

    def handler(
        messages: list[Message],
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        sample_id: int,
    ) -> str:
        user_msg = messages[-1]["content"]
        if sample_id == 0:
            # First sample fails immediately with illegal action
            return json.dumps(["9 + 9 = 18"])
        # Second sample succeeds
        if "Remaining numbers: [1, 2, 3, 4]" in user_msg:
            return json.dumps(["1 + 2 = 3"])
        if "Remaining numbers: [3, 3, 4]" in user_msg:
            return json.dumps(["3 + 3 = 6"])
        if "Remaining numbers: [4, 6]" in user_msg:
            return json.dumps(["4 * 6 = 24"])
        return json.dumps([])

    llm = MockLLMClient(handler=handler)
    budget = _budget(6)

    res = await best_of_n.solve(task, llm, budget, n=5)
    assert res.verified is True
    assert res.llm_calls == 4  # 1 failed sample + 3 steps in sample 1
    assert budget.llm_calls == 4
    assert task.final_check(res.best_state) is True


async def test_baselines_respect_exhausted_budget() -> None:
    task = Game24Task((1, 2, 3, 4))
    llm = MockLLMClient(responses=[])
    for solver in (zero_shot.solve, cot.solve, react_greedy.solve, best_of_n.solve):
        budget = _budget(0)
        res = await solver(task, llm, budget)  # type: ignore[operator]
        assert res.verified is False
        assert res.llm_calls == 0
