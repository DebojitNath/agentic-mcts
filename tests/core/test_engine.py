"""Tests for the async parallel MCTS engine (virtual loss, concurrency, fault isolation)."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from agentic_mcts.core.budget import Budget
from agentic_mcts.core.config import SearchConfig
from agentic_mcts.core.engine import search_parallel, search_parallel_with_llm
from agentic_mcts.core.mcts import search_with_llm
from agentic_mcts.core.node import Node
from agentic_mcts.llm.mock import MockLLMClient
from agentic_mcts.tasks.base import Message
from agentic_mcts.tasks.game24 import Game24Task


def _assert_no_residual_virtual_loss(node: Node) -> None:
    assert node.virtual_loss == 0
    for child in node.children:
        _assert_no_residual_virtual_loss(child)


async def test_parallel_batch_selects_distinct_leaves_via_virtual_loss() -> None:
    task = Game24Task((1, 2, 3, 4))
    cfg = SearchConfig(c=1.414, k=3, max_iterations=4, max_depth=3, parallel_leaves=3, seed=0)

    selected_in_batch: list[str | None] = []

    async def policy_fn(leaf: Node, k: int) -> list[str]:
        if leaf.depth == 0:
            return ["1 + 2 = 3", "2 + 3 = 5", "3 + 4 = 7"]
        selected_in_batch.append(leaf.action)
        return []

    async def value_fn(child: Node) -> float | None:
        return 0.6

    result = await search_parallel(task, policy_fn, value_fn, cfg)
    # Iteration 1 expands root; batch 2 selects the 3 distinct children of root.
    assert len(selected_in_batch) == 3
    assert len(set(selected_in_batch)) == 3
    _assert_no_residual_virtual_loss(result.root)


async def test_parallel_leaves_one_matches_sequential_identically() -> None:
    task = Game24Task((1, 2, 3, 4))

    def handler(messages: list[Message], *_: Any) -> str:
        user_msg = messages[-1]["content"]
        if "Propose" in user_msg:
            if "Remaining numbers: [1, 2, 3, 4]" in user_msg:
                return json.dumps(["1 + 2 = 3", "2 + 3 = 5"])
            if "Remaining numbers: [3, 3, 4]" in user_msg:
                return json.dumps(["3 + 3 = 6"])
            if "Remaining numbers: [4, 6]" in user_msg:
                return json.dumps(["4 * 6 = 24"])
            return json.dumps([])
        return json.dumps({"score": 0.85, "reason": "ok"})

    cfg = SearchConfig(c=1.414, k=2, max_iterations=10, max_depth=3, parallel_leaves=1, seed=7)
    seq_res = await search_with_llm(task, MockLLMClient(handler=handler), cfg)
    par_res = await search_parallel_with_llm(task, MockLLMClient(handler=handler), cfg)

    assert seq_res.verified == par_res.verified is True
    assert seq_res.iterations == par_res.iterations
    assert seq_res.node_count == par_res.node_count
    assert [n.action for n in seq_res.best_path] == [n.action for n in par_res.best_path]


async def test_failing_leaf_does_not_crash_batch_and_budget_never_overshoots() -> None:
    task = Game24Task((1, 2, 3, 4))
    cfg = SearchConfig(
        c=1.414,
        k=3,
        max_iterations=10,
        max_depth=3,
        parallel_leaves=3,
        max_concurrency=2,
        max_llm_calls=5,
        seed=0,
    )
    budget = Budget(
        max_iterations=cfg.max_iterations,
        max_llm_calls=cfg.max_llm_calls,
        max_total_tokens=cfg.max_total_tokens,
        wall_clock_timeout_s=cfg.wall_clock_timeout_s,
    )

    async def policy_fn(leaf: Node, k: int) -> list[str]:
        if not budget.reserve_llm_call():
            return []
        if leaf.depth == 0:
            return ["1 + 2 = 3", "2 + 3 = 5", "3 + 4 = 7"]
        if leaf.action == "1 + 2 = 3":
            raise RuntimeError("simulated leaf crash")
        return ["1 + 4 = 5"]

    async def value_fn(child: Node) -> float | None:
        if not budget.reserve_llm_call():
            return None
        return 0.7

    result = await search_parallel(task, policy_fn, value_fn, cfg, budget=budget)
    assert budget.llm_calls <= cfg.max_llm_calls
    assert result.root.expanded is True
    _assert_no_residual_virtual_loss(result.root)


async def test_parallel_wall_clock_beats_sequential_with_artificial_latency() -> None:
    task = Game24Task((1, 2, 3, 4))
    latency_s = 0.04

    def handler(messages: list[Message], *_: Any) -> str:
        user_msg = messages[-1]["content"]
        if "Propose" in user_msg:
            if "Remaining numbers: [1, 2, 3, 4]" in user_msg:
                return json.dumps(["1 + 2 = 3", "2 + 3 = 5", "3 + 4 = 7"])
            return json.dumps(["1 + 1 = 2"])
        return json.dumps({"score": 0.6, "reason": "ok"})

    seq_cfg = SearchConfig(k=3, max_iterations=5, parallel_leaves=1, max_concurrency=8, seed=0)
    par_cfg = SearchConfig(k=3, max_iterations=5, parallel_leaves=4, max_concurrency=8, seed=0)

    t0 = time.monotonic()
    await search_parallel_with_llm(
        task, MockLLMClient(handler=handler, artificial_latency_s=latency_s), seq_cfg
    )
    seq_dt = time.monotonic() - t0

    t1 = time.monotonic()
    await search_parallel_with_llm(
        task, MockLLMClient(handler=handler, artificial_latency_s=latency_s), par_cfg
    )
    par_dt = time.monotonic() - t1

    assert par_dt < seq_dt
    assert asyncio.get_running_loop() is not None
