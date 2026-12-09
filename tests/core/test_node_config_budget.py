"""Tests for Node, SearchConfig, and Budget."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_mcts.core.budget import Budget
from agentic_mcts.core.config import SearchConfig
from agentic_mcts.core.node import Node


def test_node_properties_and_path() -> None:
    root = Node(node_id=0, state="s0", depth=0)
    child = Node(node_id=1, state="s1", action="a1", parent=root, depth=1)
    grandchild = Node(node_id=2, state="s2", action="a2", parent=child, depth=2, terminal=True)

    assert root.mean_value == 0.0
    assert root.n_eff == 0

    grandchild.visits = 2
    grandchild.total_value = 1.5
    grandchild.virtual_loss = 1
    assert grandchild.n_eff == 3
    assert grandchild.mean_value == pytest.approx(0.75)
    assert grandchild.path_from_root() == [root, child, grandchild]


def test_search_config_defaults_and_json(tmp_path: Path) -> None:
    cfg = SearchConfig()
    assert cfg.c == 1.414
    assert cfg.k == 3
    assert cfg.beta == 0.7

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"c": 2.0, "k": 4, "seed": 42}), encoding="utf-8")
    loaded = SearchConfig.from_json(cfg_path)
    assert loaded.c == 2.0
    assert loaded.k == 4
    assert loaded.seed == 42
    assert loaded.max_iterations == 30


@pytest.mark.parametrize(
    "kwargs",
    [
        {"c": -0.1},
        {"k": 0},
        {"max_iterations": 0},
        {"max_depth": 0},
        {"parallel_leaves": 0},
        {"max_concurrency": 0},
        {"beta": 1.1},
        {"prune_threshold": -0.1},
        {"max_llm_calls": 0},
        {"max_total_tokens": 0},
        {"per_call_timeout_s": 0.0},
        {"wall_clock_timeout_s": -1.0},
    ],
)
def test_search_config_validation_rejects_invalid(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SearchConfig(**kwargs)  # type: ignore[arg-type]


def test_search_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="Unknown config keys"):
        SearchConfig.from_dict({"not_a_real_key": 123})


def test_budget_stops_on_max_iterations() -> None:
    budget = Budget(
        max_iterations=2,
        max_llm_calls=100,
        max_total_tokens=1000,
        wall_clock_timeout_s=60.0,
        clock=lambda: 0.0,
    )
    assert budget.try_start_iteration() is True
    assert budget.try_start_iteration() is True
    assert budget.try_start_iteration() is False
    assert budget.stop_reason == "max_iterations"


def test_budget_stops_on_max_llm_calls() -> None:
    budget = Budget(
        max_iterations=10,
        max_llm_calls=2,
        max_total_tokens=1000,
        wall_clock_timeout_s=60.0,
        clock=lambda: 0.0,
    )
    assert budget.reserve_llm_call() is True
    assert budget.reserve_llm_call() is True
    assert budget.reserve_llm_call() is False
    assert budget.stop_reason == "max_llm_calls"
    assert budget.exhausted() is True


def test_budget_stops_on_max_total_tokens() -> None:
    budget = Budget(
        max_iterations=10,
        max_llm_calls=100,
        max_total_tokens=50,
        wall_clock_timeout_s=60.0,
        clock=lambda: 0.0,
    )
    assert budget.reserve_llm_call() is True
    budget.record_tokens(50)
    assert budget.stop_reason == "max_total_tokens"
    assert budget.reserve_llm_call() is False
    assert budget.try_start_iteration() is False


def test_budget_stops_on_wall_clock_timeout() -> None:
    now = 100.0
    budget = Budget(
        max_iterations=10,
        max_llm_calls=100,
        max_total_tokens=1000,
        wall_clock_timeout_s=5.0,
        clock=lambda: now,
    )
    assert budget.try_start_iteration() is True
    now = 105.0
    assert budget.try_start_iteration() is False
    assert budget.stop_reason == "wall_clock_timeout"
