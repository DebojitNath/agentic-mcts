"""Benchmark runner: dataset freezing, compute-matched execution, and result summaries."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import subprocess
import time
import tracemalloc
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agentic_mcts.baselines import SolveResult, best_of_n, cot, react_greedy, zero_shot
from agentic_mcts.core.budget import Budget
from agentic_mcts.core.config import SearchConfig
from agentic_mcts.core.engine import search_parallel_with_llm
from agentic_mcts.eval.stats import wilson_interval
from agentic_mcts.llm.base import LLMClient
from agentic_mcts.llm.cache import CachedLLMClient
from agentic_mcts.llm.openai_compat import OpenAICompatClient, RetryingLLMClient
from agentic_mcts.tasks.game24 import Game24Task, is_solvable

ALL_METHODS = ("zero_shot", "cot", "react_greedy", "best_of_n", "mcts")


@dataclass(frozen=True, slots=True)
class PerTaskRecord:
    """Single puzzle evaluation record written to ``per_task.jsonl``."""

    puzzle_idx: int
    puzzle: list[int]
    method: str
    seed: int
    solved: bool
    llm_calls: int
    total_tokens: int
    wall_clock_s: float
    peak_memory_kb: float
    stop_reason: str
    steps: list[str]
    node_count: int = 0


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_game24_datasets(
    dev_path: str | Path,
    eval_path: str | Path,
    *,
    dev_count: int = 30,
    eval_count: int = 100,
    dev_seed: int = 0,
    eval_seed: int = 1,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Generate and freeze disjoint Game of 24 dev and eval sets on disk."""
    dev_file = Path(dev_path)
    eval_file = Path(eval_path)
    dev_file.parent.mkdir(parents=True, exist_ok=True)
    eval_file.parent.mkdir(parents=True, exist_ok=True)

    def _sample(count: int, seed: int, exclude: set[tuple[int, int, int, int]]) -> list[Any]:
        rng = random.Random(seed)
        chosen: list[tuple[int, int, int, int]] = []
        seen = set(exclude)
        while len(chosen) < count:
            cand = tuple(sorted(rng.randint(1, 13) for _ in range(4)))
            assert len(cand) == 4
            if cand in seen:
                continue
            if is_solvable(cand):
                seen.add(cand)
                chosen.append(cand)
        return chosen

    dev_puzzles = _sample(dev_count, dev_seed, set())
    eval_puzzles = _sample(eval_count, eval_seed, set(dev_puzzles))

    dev_file.write_text(
        json.dumps({"seed": dev_seed, "count": dev_count, "puzzles": dev_puzzles}, indent=2),
        encoding="utf-8",
    )
    eval_file.write_text(
        json.dumps({"seed": eval_seed, "count": eval_count, "puzzles": eval_puzzles}, indent=2),
        encoding="utf-8",
    )
    return dev_puzzles, eval_puzzles


def load_game24_dataset(path: str | Path) -> tuple[list[tuple[int, int, int, int]], str]:
    """Load a frozen Game of 24 dataset JSON and return ``(puzzles, sha256)``."""
    file_path = Path(path)
    data = json.loads(file_path.read_text(encoding="utf-8"))
    puzzles: list[tuple[int, int, int, int]] = []
    for item in data["puzzles"]:
        if len(item) != 4:
            raise ValueError(f"Expected 4 numbers in puzzle, got {item!r}")
        puzzles.append((int(item[0]), int(item[1]), int(item[2]), int(item[3])))
    return puzzles, _file_sha256(file_path)


async def run_single_method(
    method: str,
    task: Game24Task,
    llm: LLMClient,
    cfg: SearchConfig,
    budget: Budget,
) -> tuple[SolveResult, int]:
    """Execute one method on ``task`` with ``budget``; returns ``(SolveResult, node_count)``."""
    if method == "zero_shot":
        res = await zero_shot.solve(task, llm, budget, timeout_s=cfg.per_call_timeout_s)
        return res, 0
    if method == "cot":
        res = await cot.solve(task, llm, budget, timeout_s=cfg.per_call_timeout_s)
        return res, 0
    if method == "react_greedy":
        res = await react_greedy.solve(task, llm, budget, timeout_s=cfg.per_call_timeout_s)
        return res, 0
    if method == "best_of_n":
        res = await best_of_n.solve(
            task,
            llm,
            budget,
            temperature=cfg.policy_temperature,
            timeout_s=cfg.per_call_timeout_s,
        )
        return res, 0
    if method == "mcts":
        mcts_res = await search_parallel_with_llm(task, llm, cfg, budget=budget)
        steps = tuple(n.action for n in mcts_res.best_path[1:] if n.action is not None)
        return (
            SolveResult(
                best_state=mcts_res.best_state,
                steps=steps,
                verified=mcts_res.verified,
                llm_calls=budget.llm_calls,
                total_tokens=budget.total_tokens,
                stop_reason=mcts_res.stop_reason,
            ),
            mcts_res.node_count,
        )
    raise ValueError(f"Unknown method: {method!r}")


async def run_benchmark(
    *,
    puzzles: Sequence[tuple[int, int, int, int]],
    methods: Sequence[str],
    llm: LLMClient,
    cfg: SearchConfig,
    model_name: str,
    out_dir: str | Path,
    dataset_hash: str = "inline",
) -> dict[str, Any]:
    """Run ``methods`` across ``puzzles`` at matched budgets and write summary artifacts."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    per_task_path = out_path / "per_task.jsonl"
    summary_path = out_path / "summary.json"
    config_path = out_path / "config.json"

    records: list[PerTaskRecord] = []
    with per_task_path.open("w", encoding="utf-8") as f:
        for method in methods:
            for idx, puzzle in enumerate(puzzles):
                task = Game24Task(puzzle)
                budget = Budget(
                    max_iterations=cfg.max_iterations,
                    max_llm_calls=cfg.max_llm_calls,
                    max_total_tokens=cfg.max_total_tokens,
                    wall_clock_timeout_s=cfg.wall_clock_timeout_s,
                )
                was_tracing = tracemalloc.is_tracing()
                if not was_tracing:
                    tracemalloc.start()
                tracemalloc.reset_peak()
                t0 = time.monotonic()

                solve_res, node_count = await run_single_method(method, task, llm, cfg, budget)

                wall_clock_s = time.monotonic() - t0
                _, peak_bytes = tracemalloc.get_traced_memory()
                if not was_tracing:
                    tracemalloc.stop()

                solved = task.final_check(solve_res.best_state)
                rec = PerTaskRecord(
                    puzzle_idx=idx,
                    puzzle=list(puzzle),
                    method=method,
                    seed=cfg.seed,
                    solved=solved,
                    llm_calls=solve_res.llm_calls,
                    total_tokens=solve_res.total_tokens,
                    wall_clock_s=round(wall_clock_s, 6),
                    peak_memory_kb=round(peak_bytes / 1024.0, 2),
                    stop_reason=solve_res.stop_reason,
                    steps=list(solve_res.steps),
                    node_count=node_count,
                )
                records.append(rec)
                f.write(json.dumps(asdict(rec)) + "\n")

    method_summaries: dict[str, Any] = {}
    for method in methods:
        m_recs = [r for r in records if r.method == method]
        n = len(m_recs)
        successes = sum(1 for r in m_recs if r.solved)
        ci_low, ci_high = wilson_interval(successes, n) if n > 0 else (0.0, 0.0)
        method_summaries[method] = {
            "total": n,
            "solved": successes,
            "accuracy": round(successes / n, 4) if n > 0 else 0.0,
            "wilson_95_ci": [round(ci_low, 4), round(ci_high, 4)],
            "mean_llm_calls": round(sum(r.llm_calls for r in m_recs) / n, 2) if n > 0 else 0.0,
            "mean_tokens": round(sum(r.total_tokens for r in m_recs) / n, 2) if n > 0 else 0.0,
            "mean_wall_clock_s": (
                round(sum(r.wall_clock_s for r in m_recs) / n, 4) if n > 0 else 0.0
            ),
        }

    summary = {
        "model": model_name,
        "seed": cfg.seed,
        "max_llm_calls": cfg.max_llm_calls,
        "dataset_hash": dataset_hash,
        "git_commit": _git_commit_hash(),
        "methods": method_summaries,
    }
    config_path.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


async def _run_cli(args: argparse.Namespace) -> int:
    puzzles, dataset_hash = load_game24_dataset(args.dataset)
    if args.limit is not None:
        puzzles = puzzles[: args.limit]

    api_key = os.environ.get(args.api_key_env)
    raw_client = OpenAICompatClient(model=args.model, base_url=args.base_url, api_key=api_key)
    client: LLMClient = RetryingLLMClient(raw_client, seed=args.seed)
    if not args.no_cache:
        client = CachedLLMClient(client, cache_dir=Path(args.cache_dir), model=args.model)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    curve_rows: list[dict[str, Any]] = []

    try:
        for idx, budget_calls in enumerate(args.budgets):
            methods = args.methods if idx == len(args.budgets) - 1 else ("best_of_n", "mcts")
            cfg = SearchConfig(
                max_iterations=budget_calls,
                max_llm_calls=budget_calls,
                parallel_leaves=args.parallel_leaves,
                max_concurrency=args.max_concurrency,
                prune_threshold=args.prune_threshold,
                seed=args.seed,
            )
            run_dir = out_root / f"budget_{budget_calls}_seed_{args.seed}"
            summary = await run_benchmark(
                puzzles=puzzles,
                methods=methods,
                llm=client,
                cfg=cfg,
                model_name=args.model,
                out_dir=run_dir,
                dataset_hash=dataset_hash,
            )
            for method, stats in summary["methods"].items():
                curve_rows.append(
                    {
                        "budget_calls": budget_calls,
                        "method": method,
                        **stats,
                    }
                )
                print(
                    f"[budget={budget_calls}] {method:12s} | "
                    f"acc={stats['accuracy']:.3f} CI={stats['wilson_95_ci']} | "
                    f"calls={stats['mean_llm_calls']:.1f} tok={stats['mean_tokens']:.0f}"
                )
    finally:
        await raw_client.aclose()

    curve_path = out_root / f"curve_seed_{args.seed}.json"
    curve_path.write_text(json.dumps(curve_rows, indent=2), encoding="utf-8")
    print(f"Saved curve summary to {curve_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running Phase 5 benchmarks."""
    parser = argparse.ArgumentParser(description="Run Game of 24 benchmarks and budget curves.")
    parser.add_argument("--dataset", default="results/game24/eval_set.json", help="Dataset JSON")
    parser.add_argument("--out-dir", default="results/game24", help="Output directory")
    parser.add_argument("--model", default="qwen2.5:3b-instruct", help="LLM model name")
    parser.add_argument("--base-url", default="http://localhost:11434/v1", help="OpenAI-compat URL")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var for API key")
    parser.add_argument("--cache-dir", default="traces/cache", help="Response cache directory")
    parser.add_argument("--no-cache", action="store_true", help="Disable response cache")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed")
    parser.add_argument("--parallel-leaves", type=int, default=4, help="MCTS parallel_leaves")
    parser.add_argument("--max-concurrency", type=int, default=4, help="Max concurrent HTTP calls")
    parser.add_argument(
        "--prune-threshold", type=float, default=0.0, help="MCTS critic prune threshold"
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max puzzles to run")
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=[10, 20, 40],
        help="LLM-call budgets (last budget runs all --methods; earlier run best_of_n & mcts)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(ALL_METHODS),
        choices=list(ALL_METHODS),
        help="Methods to run at the final budget",
    )
    args = parser.parse_args(argv)
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
