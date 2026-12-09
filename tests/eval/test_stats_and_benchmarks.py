"""Tests for eval/stats.py and eval/benchmarks.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_mcts.core.config import SearchConfig
from agentic_mcts.eval.benchmarks import (
    ALL_METHODS,
    freeze_game24_datasets,
    load_game24_dataset,
    run_benchmark,
)
from agentic_mcts.eval.stats import mean_std, paired_comparison, wilson_interval
from agentic_mcts.llm.mock import MockLLMClient
from agentic_mcts.tasks.base import Message


def test_wilson_interval_hand_computed() -> None:
    # 50 / 100 at z=1.96: center ~ 0.5, half_width ~ 0.0956
    low, high = wilson_interval(50, 100, z=1.96)
    z2 = 1.96**2
    denom = 1.0 + z2 / 100
    expected_center = (0.5 + z2 / 200) / denom
    expected_half = (1.96 * ((0.25 + z2 / 400) / 100) ** 0.5) / denom
    assert low == pytest.approx(expected_center - expected_half)
    assert high == pytest.approx(expected_center + expected_half)

    low0, high0 = wilson_interval(0, 10)
    assert low0 == 0.0
    assert 0.0 < high0 < 0.4

    low1, high1 = wilson_interval(10, 10)
    assert 0.6 < low1 < 1.0
    assert high1 == pytest.approx(1.0)


def test_paired_comparison_and_mean_std() -> None:
    comp = paired_comparison([True, True, False, False], [True, False, True, False])
    assert comp.both_solved == 1
    assert comp.a_only == 1
    assert comp.b_only == 1
    assert comp.neither == 1
    assert comp.total == 4

    m, s = mean_std([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    assert m == pytest.approx(5.0)
    assert s == pytest.approx((32.0 / 7.0) ** 0.5)


def test_freeze_and_load_datasets_are_disjoint_and_deterministic(tmp_path: Path) -> None:
    d1, e1 = freeze_game24_datasets(
        tmp_path / "dev1.json",
        tmp_path / "eval1.json",
        dev_count=5,
        eval_count=10,
        dev_seed=0,
        eval_seed=1,
    )
    d2, e2 = freeze_game24_datasets(
        tmp_path / "dev2.json",
        tmp_path / "eval2.json",
        dev_count=5,
        eval_count=10,
        dev_seed=0,
        eval_seed=1,
    )
    assert d1 == d2
    assert e1 == e2
    assert set(d1).isdisjoint(set(e1))

    loaded, sha = load_game24_dataset(tmp_path / "eval1.json")
    assert loaded == e1
    assert len(sha) == 64


async def test_run_benchmark_deterministic_with_mock_llm(tmp_path: Path) -> None:
    puzzles = [(1, 2, 3, 4), (2, 3, 4, 5)]

    def handler(messages: list[Message], *_: Any) -> str:
        user_msg = messages[-1]["content"]
        if "Initial state:" in user_msg:
            return json.dumps(["1 + 2 = 3", "3 + 3 = 6", "4 * 6 = 24"])
        if "Propose" in user_msg:
            if "Remaining numbers: [1, 2, 3, 4]" in user_msg:
                return json.dumps(["1 + 2 = 3"])
            if "Remaining numbers: [3, 3, 4]" in user_msg:
                return json.dumps(["3 + 3 = 6"])
            if "Remaining numbers: [4, 6]" in user_msg:
                return json.dumps(["4 * 6 = 24"])
            return json.dumps([])
        return json.dumps({"score": 0.9, "reason": "ok"})

    cfg = SearchConfig(
        k=2,
        max_iterations=5,
        max_depth=3,
        parallel_leaves=1,
        max_llm_calls=10,
        seed=0,
    )
    out_dir = tmp_path / "run"
    summary = await run_benchmark(
        puzzles=puzzles,
        methods=ALL_METHODS,
        llm=MockLLMClient(handler=handler),
        cfg=cfg,
        model_name="mock-model",
        out_dir=out_dir,
    )

    assert set(summary["methods"].keys()) == set(ALL_METHODS)
    # Puzzle (1, 2, 3, 4) is solved by all methods; (2, 3, 4, 5) is not.
    for method in ALL_METHODS:
        assert summary["methods"][method]["total"] == 2
        assert summary["methods"][method]["solved"] == 1
        assert summary["methods"][method]["accuracy"] == 0.5
        assert summary["methods"][method]["mean_llm_calls"] <= cfg.max_llm_calls

    assert (out_dir / "config.json").exists()
    assert (out_dir / "summary.json").exists()
    lines = (out_dir / "per_task.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(ALL_METHODS) * len(puzzles)
