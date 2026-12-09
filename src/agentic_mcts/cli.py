"""CLI entrypoint for running Agentic MCTS on a single puzzle."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

from agentic_mcts.core.budget import Budget
from agentic_mcts.core.config import SearchConfig
from agentic_mcts.core.mcts import search_with_llm
from agentic_mcts.eval.trace import TraceWriter
from agentic_mcts.llm.base import LLMClient
from agentic_mcts.llm.cache import CachedLLMClient
from agentic_mcts.llm.openai_compat import OpenAICompatClient, RetryingLLMClient
from agentic_mcts.tasks.game24 import Game24Task, generate_puzzles


def _parse_puzzle(raw: str) -> tuple[int, int, int, int]:
    parts = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 comma-separated integers, got {raw!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def _load_run_config(path: Path) -> tuple[SearchConfig, dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a JSON object")
    search_dict = raw.get("search", raw)
    llm_dict = raw.get("llm", {})
    return SearchConfig.from_dict(search_dict), dict(llm_dict)


async def run_cli(args: argparse.Namespace) -> int:
    """Execute a single Game of 24 search from CLI arguments."""
    cfg, llm_cfg = _load_run_config(Path(args.config))

    if args.puzzle:
        numbers = _parse_puzzle(args.puzzle)
    else:
        numbers = generate_puzzles(1, seed=cfg.seed)[0]

    task = Game24Task(numbers)
    model = args.model or str(llm_cfg.get("model", ""))
    base_url = args.base_url or str(llm_cfg.get("base_url", "http://localhost:11434/v1"))
    api_key_env = str(llm_cfg.get("api_key_env", "OPENAI_API_KEY"))
    api_key = os.environ.get(api_key_env)
    cache_dir = llm_cfg.get("cache_dir")

    run_id = f"game24-{int(time.time())}"
    trace_path = Path(args.trace_dir) / f"{run_id}.jsonl"

    budget = Budget(
        max_iterations=cfg.max_iterations,
        max_llm_calls=cfg.max_llm_calls,
        max_total_tokens=cfg.max_total_tokens,
        wall_clock_timeout_s=cfg.wall_clock_timeout_s,
    )

    raw_client = OpenAICompatClient(model=model, base_url=base_url, api_key=api_key)
    client: LLMClient = RetryingLLMClient(raw_client, seed=cfg.seed, budget=budget)
    if cache_dir and not args.no_cache:
        client = CachedLLMClient(client, cache_dir=Path(cache_dir), model=model)

    try:
        with TraceWriter(trace_path, run_id=run_id) as trace:
            result = await search_with_llm(task, client, cfg, budget=budget, trace=trace)
    finally:
        await raw_client.aclose()

    steps = [n.action for n in result.best_path[1:] if n.action is not None]
    print(f"Puzzle:       {numbers}")
    print(f"Model:        {model}")
    print(f"Verified:     {result.verified}")
    print(f"Final check:  {task.final_check(result.best_state)}")
    print(f"Path:         {steps}")
    print(f"Best state:   {task.render(result.best_state)}")
    print(f"Iterations:   {result.iterations}")
    print(f"LLM calls:    {budget.llm_calls}")
    print(f"Total tokens: {budget.total_tokens}")
    print(f"Stop reason:  {result.stop_reason}")
    print(f"Trace:        {trace_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run the async entrypoint."""
    parser = argparse.ArgumentParser(description="Run Agentic MCTS on a Game of 24 puzzle.")
    parser.add_argument("--config", default="configs/game24.json", help="Path to JSON config")
    parser.add_argument("--puzzle", default=None, help='Comma-separated 4 numbers, e.g. "1,2,3,4"')
    parser.add_argument("--model", default=None, help="Override LLM model name")
    parser.add_argument("--base-url", default=None, help="Override OpenAI-compat base URL")
    parser.add_argument("--trace-dir", default="traces", help="Directory for JSONL traces")
    parser.add_argument("--no-cache", action="store_true", help="Disable on-disk response cache")
    args = parser.parse_args(argv)
    return asyncio.run(run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
