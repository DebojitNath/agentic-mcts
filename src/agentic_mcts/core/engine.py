"""Async parallel MCTS engine with batch virtual-loss selection and concurrency limits."""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from typing import Any

from agentic_mcts.core.budget import Budget
from agentic_mcts.core.config import SearchConfig
from agentic_mcts.core.mcts import (
    PolicyFn,
    SearchResult,
    ValueFn,
    _evaluate_child,
    backpropagate,
    extract_best_path,
    make_llm_critic,
    make_llm_policy,
    release_virtual_loss,
    search,
    select,
)
from agentic_mcts.core.node import Node
from agentic_mcts.eval.trace import TraceWriter
from agentic_mcts.llm.base import LLMClient
from agentic_mcts.llm.mock import MockLLMClient
from agentic_mcts.tasks.base import Task
from agentic_mcts.tasks.game24 import Game24Task


@dataclass(frozen=True, slots=True)
class _LeafExpansionOutput:
    """Pure result of expanding and evaluating one leaf before tree mutation."""

    proposed_count: int
    evaluations: list[tuple[Node, float | None, float | None]]


def _wrap_policy_with_semaphore(policy_fn: PolicyFn, sem: asyncio.Semaphore) -> PolicyFn:
    async def _wrapped(leaf: Node, k: int) -> list[str]:
        async with sem:
            return await policy_fn(leaf, k)

    return _wrapped


def _wrap_value_with_semaphore(value_fn: ValueFn, sem: asyncio.Semaphore) -> ValueFn:
    async def _wrapped(child: Node) -> float | None:
        async with sem:
            return await value_fn(child)

    return _wrapped


async def _expand_and_evaluate_leaf(
    leaf: Node,
    task: Task,
    policy_fn: PolicyFn,
    value_fn: ValueFn,
    cfg: SearchConfig,
) -> _LeafExpansionOutput:
    """Expand ``leaf`` and evaluate its valid children without mutating the shared tree."""
    actions = await policy_fn(leaf, cfg.k)
    seen_states: set[Any] = set()
    temp_children: list[Node] = []
    for action in actions:
        next_state = task.apply(leaf.state, action)
        if next_state is None or next_state in seen_states:
            continue
        seen_states.add(next_state)
        temp_children.append(
            Node(
                node_id=-1,
                state=next_state,
                action=action,
                parent=leaf,
                depth=leaf.depth + 1,
                terminal=task.is_terminal(next_state),
            )
        )

    if not temp_children:
        return _LeafExpansionOutput(proposed_count=len(actions), evaluations=[])

    evaluations = await asyncio.gather(
        *(_evaluate_child(child, task, value_fn, cfg.beta) for child in temp_children)
    )
    return _LeafExpansionOutput(proposed_count=len(actions), evaluations=list(evaluations))


async def search_parallel(
    task: Task,
    policy_fn: PolicyFn,
    value_fn: ValueFn,
    cfg: SearchConfig,
    *,
    budget: Budget | None = None,
    trace: TraceWriter | None = None,
) -> SearchResult:
    """Run parallel MCTS using virtual loss for batch selection and a concurrency semaphore.

    When ``cfg.parallel_leaves == 1``, delegates directly to sequential ``search()``
    so the two paths behave identically for ablations.
    """
    if cfg.parallel_leaves == 1:
        return await search(task, policy_fn, value_fn, cfg, budget=budget, trace=trace)

    if budget is None:
        budget = Budget(
            max_iterations=cfg.max_iterations,
            max_llm_calls=cfg.max_llm_calls,
            max_total_tokens=cfg.max_total_tokens,
            wall_clock_timeout_s=cfg.wall_clock_timeout_s,
        )

    sem = asyncio.Semaphore(cfg.max_concurrency)
    guarded_policy = _wrap_policy_with_semaphore(policy_fn, sem)
    guarded_value = _wrap_value_with_semaphore(value_fn, sem)

    rng = random.Random(cfg.seed)
    effective_max_depth = min(cfg.max_depth, task.max_depth)
    initial_state = task.initial_state()
    root = Node(
        node_id=0,
        state=initial_state,
        depth=0,
        terminal=task.is_terminal(initial_state),
    )
    next_node_id = 1
    solved_node: Node | None = None
    stop_reason: str | None = None

    if trace is not None:
        trace.log(
            "run_start",
            task=task.name,
            seed=cfg.seed,
            k=cfg.k,
            c=cfg.c,
            max_iterations=cfg.max_iterations,
            parallel_leaves=cfg.parallel_leaves,
        )

    while solved_node is None and not budget.exhausted():
        selected_leaves: list[Node] = []
        seen_leaf_ids: set[int] = set()

        for _ in range(cfg.parallel_leaves):
            if budget.exhausted():
                break
            leaf = select(root, effective_max_depth, cfg.c, rng, add_virtual_loss=True)
            if leaf.node_id in seen_leaf_ids:
                # Duplicate leaf in the same batch (e.g. unexpanded root); release virtual loss
                # and stop filling this batch without consuming an iteration.
                release_virtual_loss(leaf)
                break
            if not budget.try_start_iteration():
                release_virtual_loss(leaf)
                break
            seen_leaf_ids.add(leaf.node_id)
            selected_leaves.append(leaf)
            if trace is not None:
                trace.log(
                    "select",
                    iteration=budget.iterations,
                    node_id=leaf.node_id,
                    depth=leaf.depth,
                )

        if not selected_leaves:
            break

        expandable: list[Node] = []
        for leaf in selected_leaves:
            if leaf.terminal:
                release_virtual_loss(leaf)
                v_det = task.deterministic_value(leaf.state)
                if v_det is not None:
                    if v_det == 1.0:
                        solved_node = leaf
                        stop_reason = "solved"
                        break
                    backpropagate(leaf, v_det)
                    if trace is not None:
                        trace.log("backprop", node_id=leaf.node_id, value=v_det)
                else:
                    backpropagate(leaf, 0.0)
                    if trace is not None:
                        trace.log("backprop", node_id=leaf.node_id, value=0.0)
            elif leaf.depth >= effective_max_depth:
                release_virtual_loss(leaf)
                backpropagate(leaf, 0.0)
                if trace is not None:
                    trace.log("backprop", node_id=leaf.node_id, value=0.0)
            else:
                leaf.expanded = True
                expandable.append(leaf)

        if solved_node is not None:
            for rem in expandable:
                release_virtual_loss(rem)
            break

        if not expandable:
            continue

        batch_results = await asyncio.gather(
            *(
                _expand_and_evaluate_leaf(leaf, task, guarded_policy, guarded_value, cfg)
                for leaf in expandable
            ),
            return_exceptions=True,
        )

        for leaf, res in zip(expandable, batch_results, strict=True):
            release_virtual_loss(leaf)
            if isinstance(res, BaseException):
                if trace is not None:
                    trace.log(
                        "discard_child",
                        node_id=leaf.node_id,
                        action=leaf.action,
                        reason=f"leaf_error:{type(res).__name__}",
                    )
                backpropagate(leaf, 0.0)
                continue

            valid_children: list[Node] = []
            for child, value, v_det in res.evaluations:
                child.node_id = next_node_id
                next_node_id += 1
                if value is None:
                    if trace is not None:
                        trace.log(
                            "discard_child",
                            node_id=child.node_id,
                            action=child.action,
                            reason="critic_unparseable",
                        )
                    continue
                valid_children.append(child)
                if trace is not None:
                    trace.log("evaluate", node_id=child.node_id, value=value, v_det=v_det)
                backpropagate(child, value)
                if trace is not None:
                    trace.log("backprop", node_id=child.node_id, value=value)
                if value < cfg.prune_threshold:
                    child.pruned = True
                    if trace is not None:
                        trace.log(
                            "prune",
                            node_id=child.node_id,
                            value=value,
                            threshold=cfg.prune_threshold,
                        )
                if child.terminal and v_det == 1.0 and solved_node is None:
                    solved_node = child

            if trace is not None:
                trace.log(
                    "expand",
                    parent_id=leaf.node_id,
                    proposed=res.proposed_count,
                    valid=len(valid_children),
                )

            leaf.children.extend(valid_children)
            if not valid_children:
                backpropagate(leaf, 0.0)
                if trace is not None:
                    trace.log("backprop", node_id=leaf.node_id, value=0.0)

        if solved_node is not None:
            stop_reason = "solved"
            break

    if stop_reason is None:
        stop_reason = budget.check_stop_reason() or "stopped"
        if trace is not None:
            trace.log("budget_stop", reason=stop_reason)

    best_path, verified = extract_best_path(root, solved_node)
    if trace is not None:
        trace.log(
            "run_end",
            verified=verified,
            stop_reason=stop_reason,
            iterations=budget.iterations,
            llm_calls=budget.llm_calls,
            total_tokens=budget.total_tokens,
            node_count=next_node_id,
        )
    return SearchResult(
        root=root,
        best_path=best_path,
        best_state=best_path[-1].state,
        verified=verified,
        iterations=budget.iterations,
        stop_reason=stop_reason,
        node_count=next_node_id,
    )


async def search_parallel_with_llm(
    task: Task,
    llm: LLMClient,
    cfg: SearchConfig,
    *,
    budget: Budget | None = None,
    trace: TraceWriter | None = None,
) -> SearchResult:
    """Run parallel MCTS using an ``LLMClient`` for policy and critic calls."""
    active_budget = budget or Budget(
        max_iterations=cfg.max_iterations,
        max_llm_calls=cfg.max_llm_calls,
        max_total_tokens=cfg.max_total_tokens,
        wall_clock_timeout_s=cfg.wall_clock_timeout_s,
    )
    policy_fn = make_llm_policy(task, llm, cfg, active_budget, trace=trace)
    value_fn = make_llm_critic(task, llm, cfg, active_budget, trace=trace)
    return await search_parallel(task, policy_fn, value_fn, cfg, budget=active_budget, trace=trace)


async def _run_latency_comparison(latency_s: float = 0.05) -> None:
    """Compare sequential vs parallel wall-clock time using MockLLMClient."""
    import json

    task = Game24Task((1, 2, 3, 4))

    def handler(*_args: Any) -> str:
        messages = _args[0]
        if "Propose" in messages[-1]["content"]:
            return json.dumps(["1 + 2 = 3", "2 + 3 = 5", "3 + 4 = 7"])
        return json.dumps({"score": 0.6, "reason": "ok"})

    seq_cfg = SearchConfig(k=3, max_iterations=8, parallel_leaves=1, max_concurrency=8, seed=0)
    par_cfg = SearchConfig(k=3, max_iterations=8, parallel_leaves=4, max_concurrency=8, seed=0)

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

    print(f"Sequential (parallel_leaves=1): {seq_dt:.3f}s")
    print(f"Parallel   (parallel_leaves=4): {par_dt:.3f}s")


if __name__ == "__main__":
    asyncio.run(_run_latency_comparison())
