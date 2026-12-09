"""Tests for core MCTS UCB1, backpropagation, selection, virtual loss, and search."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pytest

from agentic_mcts.core.budget import Budget
from agentic_mcts.core.config import SearchConfig
from agentic_mcts.core.mcts import (
    backpropagate,
    release_virtual_loss,
    search,
    select,
    ucb1,
)
from agentic_mcts.core.node import Node
from agentic_mcts.tasks.base import Message


def test_ucb1_matches_hand_computation_and_unvisited_is_inf() -> None:
    parent = Node(node_id=0, state="root", depth=0)
    parent.visits = 10

    unvisited = Node(node_id=1, state="c0", parent=parent, depth=1)
    assert ucb1(unvisited, parent.n_eff, c=1.414) == math.inf

    visited = Node(node_id=2, state="c1", parent=parent, depth=1)
    visited.visits = 4
    visited.total_value = 3.0  # Q/N = 0.75
    c = 1.5
    expected = 0.75 + 1.5 * math.sqrt(math.log(10) / 4)
    assert ucb1(visited, parent.n_eff, c=c) == pytest.approx(expected)


def test_backpropagate_updates_ancestry_only_and_clamps() -> None:
    root = Node(node_id=0, state="root", depth=0)
    left = Node(node_id=1, state="left", parent=root, depth=1)
    right = Node(node_id=2, state="right", parent=root, depth=1)
    leaf = Node(node_id=3, state="leaf", parent=left, depth=2)

    backpropagate(leaf, 0.8)
    assert leaf.visits == 1 and leaf.total_value == pytest.approx(0.8)
    assert left.visits == 1 and left.total_value == pytest.approx(0.8)
    assert root.visits == 1 and root.total_value == pytest.approx(0.8)
    assert right.visits == 0 and right.total_value == 0.0

    backpropagate(right, 2.5)  # clamped to 1.0
    assert right.visits == 1 and right.total_value == pytest.approx(1.0)
    assert root.visits == 2 and root.total_value == pytest.approx(1.8)
    assert left.visits == 1


def test_selection_prefers_high_value_at_low_c_and_explores_at_high_c() -> None:
    root = Node(node_id=0, state="root", depth=0)
    root.expanded = True
    root.visits = 100

    high_val = Node(node_id=1, state="high", parent=root, depth=1)
    high_val.visits = 95
    high_val.total_value = 95 * 0.9

    low_visit = Node(node_id=2, state="low", parent=root, depth=1)
    low_visit.visits = 5
    low_visit.total_value = 5 * 0.4

    root.children = [high_val, low_visit]

    rng = random.Random(0)
    picked_low_c = select(root, max_depth=3, c=0.1, rng=rng)
    assert picked_low_c is high_val

    picked_high_c = select(root, max_depth=3, c=2.0, rng=rng)
    assert picked_high_c is low_visit


def test_virtual_loss_lowers_score_and_releases_cleanly() -> None:
    root = Node(node_id=0, state="root", depth=0)
    root.expanded = True
    root.visits = 10

    c1 = Node(node_id=1, state="c1", parent=root, depth=1)
    c1.visits = 5
    c1.total_value = 4.0  # mean 0.8

    c2 = Node(node_id=2, state="c2", parent=root, depth=1)
    c2.visits = 5
    c2.total_value = 3.9  # mean 0.78

    root.children = [c1, c2]

    score_before = ucb1(c1, root.n_eff, c=1.0)
    rng = random.Random(0)

    first = select(root, max_depth=3, c=1.0, rng=rng, add_virtual_loss=True)
    assert first is c1
    assert root.virtual_loss == 1
    assert c1.virtual_loss == 1
    assert ucb1(c1, root.n_eff, c=1.0) < score_before

    second = select(root, max_depth=3, c=1.0, rng=rng, add_virtual_loss=True)
    assert second is c2
    assert root.virtual_loss == 2
    assert c2.virtual_loss == 1

    release_virtual_loss(first)
    release_virtual_loss(second)
    assert root.virtual_loss == 0
    assert c1.virtual_loss == 0
    assert c2.virtual_loss == 0


@dataclass(frozen=True)
class _TinyState:
    pos: int
    steps: int


class _FakeTinyTask:
    """Toy 1D walk from 0 to target=2 in at most 2 steps."""

    name = "tiny"
    max_depth = 2

    def initial_state(self) -> _TinyState:
        return _TinyState(pos=0, steps=0)

    def is_terminal(self, state: _TinyState) -> bool:
        return state.steps >= self.max_depth or state.pos == 2

    def apply(self, state: _TinyState, action: str) -> _TinyState | None:
        if action == "+1":
            return _TinyState(pos=state.pos + 1, steps=state.steps + 1)
        if action == "-1":
            return _TinyState(pos=state.pos - 1, steps=state.steps + 1)
        return None  # illegal action

    def propose_messages(self, state: _TinyState, k: int) -> list[Message]:
        return []

    def parse_actions(self, raw: str) -> list[str]:
        return []

    def critic_messages(self, state: _TinyState) -> list[Message]:
        return []

    def deterministic_value(self, state: _TinyState) -> float | None:
        if self.is_terminal(state):
            return 1.0 if state.pos == 2 else 0.0
        return None

    def final_check(self, state: _TinyState) -> bool:
        return state.pos == 2

    def render(self, state: _TinyState) -> str:
        return f"pos={state.pos} steps={state.steps}"


async def test_search_solves_fake_tiny_task_offline() -> None:
    task = _FakeTinyTask()
    cfg = SearchConfig(c=1.0, k=3, max_iterations=10, max_depth=2, prune_threshold=0.1, seed=0)

    async def policy_fn(node: Node, k: int) -> list[str]:
        # Includes an illegal action "bogus" and a duplicate "+1" to test validation/dedup.
        return ["+1", "bogus", "-1", "+1"]

    async def value_fn(node: Node) -> float | None:
        state: _TinyState = node.state
        return 0.8 if state.pos > 0 else 0.05  # "-1" gets pruned (< 0.1)

    result = await search(task, policy_fn, value_fn, cfg)
    assert result.verified is True
    assert result.stop_reason == "solved"
    assert task.final_check(result.best_state) is True
    assert [n.action for n in result.best_path[1:]] == ["+1", "+1"]


async def test_search_stops_when_budget_exhausted() -> None:
    task = _FakeTinyTask()
    cfg = SearchConfig(c=1.0, k=2, max_iterations=10, max_depth=2, seed=0)
    budget = Budget(
        max_iterations=1,
        max_llm_calls=100,
        max_total_tokens=1000,
        wall_clock_timeout_s=60.0,
        clock=lambda: 0.0,
    )

    async def policy_fn(node: Node, k: int) -> list[str]:
        return ["+1", "-1"]

    async def value_fn(node: Node) -> float | None:
        return 0.5

    result = await search(task, policy_fn, value_fn, cfg, budget=budget)
    assert result.verified is False
    assert result.iterations == 1
    assert result.stop_reason == "max_iterations"
