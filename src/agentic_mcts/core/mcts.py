"""Sequential MCTS: UCB1 selection, expansion, evaluation, backprop, and result extraction."""

from __future__ import annotations

import asyncio
import json
import math
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from agentic_mcts.core.budget import Budget
from agentic_mcts.core.config import SearchConfig
from agentic_mcts.core.node import Node
from agentic_mcts.eval.trace import TraceWriter
from agentic_mcts.llm.base import LLMClient, LLMError
from agentic_mcts.tasks.base import Task

PolicyFn = Callable[[Node, int], Awaitable[list[str]]]
ValueFn = Callable[[Node], Awaitable[float | None]]


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Output of an MCTS search run."""

    root: Node
    best_path: list[Node]
    best_state: Any
    verified: bool
    iterations: int
    stop_reason: str
    node_count: int


def clamp01(value: float) -> float:
    """Clamp a scalar value to [0.0, 1.0] so UCB1 exploration scale stays well-behaved."""
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def ucb1(node: Node, parent_n_eff: int, c: float) -> float:
    """Compute UCB1 score for ``node`` given its parent's effective visit count.

    Virtual loss increments ``n_eff`` without increasing ``total_value``, which
    temporarily lowers the score of in-flight paths during parallel selection.
    """
    n_eff = node.n_eff
    if n_eff == 0:
        return math.inf
    exploitation = node.total_value / n_eff
    if parent_n_eff <= 0:
        return exploitation
    exploration = c * math.sqrt(math.log(parent_n_eff) / n_eff)
    return exploitation + exploration


def select(
    root: Node,
    max_depth: int,
    c: float,
    rng: random.Random,
    *,
    add_virtual_loss: bool = False,
) -> Node:
    """Select a leaf node from ``root`` using UCB1, optionally applying virtual loss."""
    node = root
    while True:
        if add_virtual_loss:
            node.virtual_loss += 1
        if not node.expanded or node.terminal or node.depth >= max_depth:
            return node
        candidates = [child for child in node.children if not child.pruned]
        if not candidates:
            return node

        parent_n_eff = node.n_eff
        best_score = -math.inf
        best_children: list[Node] = []
        for child in candidates:
            score = ucb1(child, parent_n_eff, c)
            if score > best_score:
                best_score = score
                best_children = [child]
            elif score == best_score:
                best_children.append(child)

        node = rng.choice(best_children) if len(best_children) > 1 else best_children[0]


def release_virtual_loss(leaf: Node) -> None:
    """Release one unit of virtual loss along the path from ``leaf`` to root."""
    cur: Node | None = leaf
    while cur is not None:
        if cur.virtual_loss <= 0:
            raise ValueError(f"Cannot release virtual_loss on {cur!r}: already 0")
        cur.virtual_loss -= 1
        cur = cur.parent


def backpropagate(node: Node, value: float) -> None:
    """Backpropagate a clamped value in [0, 1] from ``node`` up to the root."""
    v = clamp01(value)
    cur: Node | None = node
    while cur is not None:
        cur.visits += 1
        cur.total_value += v
        cur = cur.parent


def extract_best_path(
    root: Node,
    solved_node: Node | None = None,
) -> tuple[list[Node], bool]:
    """Extract the winning path if solved, otherwise follow the most-visited child."""
    if solved_node is not None:
        return solved_node.path_from_root(), True

    path = [root]
    cur = root
    while cur.children:
        pool = [child for child in cur.children if not child.pruned]
        if not pool:
            pool = cur.children
        cur = max(pool, key=lambda n: (n.visits, n.mean_value, -n.node_id))
        path.append(cur)
    return path, False


async def _evaluate_child(
    child: Node,
    task: Task,
    value_fn: ValueFn,
    beta: float,
) -> tuple[Node, float | None, float | None]:
    """Evaluate a single newly expanded child node.

    Returns ``(child, combined_value, deterministic_value)``. If ``combined_value``
    is ``None``, the critic failed to produce a valid score and the child is discarded.
    """
    v_det = task.deterministic_value(child.state)
    if child.terminal and v_det is not None:
        return child, clamp01(v_det), v_det

    v_crit = await value_fn(child)
    if v_crit is None:
        return child, None, v_det

    v_crit_clamped = clamp01(v_crit)
    if v_det is not None:
        combined = beta * clamp01(v_det) + (1.0 - beta) * v_crit_clamped
    else:
        combined = v_crit_clamped
    return child, clamp01(combined), v_det


async def search(
    task: Task,
    policy_fn: PolicyFn,
    value_fn: ValueFn,
    cfg: SearchConfig,
    *,
    budget: Budget | None = None,
    trace: TraceWriter | None = None,
) -> SearchResult:
    """Run sequential MCTS until a verified solution is found or the budget stops."""
    if budget is None:
        budget = Budget(
            max_iterations=cfg.max_iterations,
            max_llm_calls=cfg.max_llm_calls,
            max_total_tokens=cfg.max_total_tokens,
            wall_clock_timeout_s=cfg.wall_clock_timeout_s,
        )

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
        )

    while solved_node is None and budget.try_start_iteration():
        leaf = select(root, effective_max_depth, cfg.c, rng, add_virtual_loss=False)
        if trace is not None:
            trace.log("select", iteration=budget.iterations, node_id=leaf.node_id, depth=leaf.depth)

        if leaf.terminal:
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
            continue

        if leaf.depth >= effective_max_depth:
            backpropagate(leaf, 0.0)
            if trace is not None:
                trace.log("backprop", node_id=leaf.node_id, value=0.0)
            continue

        leaf.expanded = True
        actions = await policy_fn(leaf, cfg.k)

        seen_states: set[Any] = set()
        new_children: list[Node] = []
        for action in actions:
            next_state = task.apply(leaf.state, action)
            if next_state is None or next_state in seen_states:
                continue
            seen_states.add(next_state)
            child = Node(
                node_id=next_node_id,
                state=next_state,
                action=action,
                parent=leaf,
                depth=leaf.depth + 1,
                terminal=task.is_terminal(next_state),
            )
            next_node_id += 1
            new_children.append(child)

        if trace is not None:
            trace.log(
                "expand",
                parent_id=leaf.node_id,
                proposed=len(actions),
                valid=len(new_children),
            )

        if not new_children:
            backpropagate(leaf, 0.0)
            if trace is not None:
                trace.log("backprop", node_id=leaf.node_id, value=0.0)
            continue

        leaf.children.extend(new_children)
        evaluations = await asyncio.gather(
            *(_evaluate_child(child, task, value_fn, cfg.beta) for child in new_children)
        )

        kept_children: list[Node] = []
        for child, value, v_det in evaluations:
            if value is None:
                if trace is not None:
                    trace.log(
                        "discard_child",
                        node_id=child.node_id,
                        action=child.action,
                        reason="critic_unparseable",
                    )
                continue
            kept_children.append(child)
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

        leaf.children = kept_children
        if not kept_children:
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


def parse_critic_score(raw: str) -> float | None:
    """Strictly parse critic JSON ``{"score": <0..1>, "reason": ...}``."""
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or "score" not in data:
        return None
    score = data["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    val = float(score)
    if math.isnan(val) or math.isinf(val) or not (0.0 <= val <= 1.0):
        return None
    return val


def make_llm_policy(
    task: Task,
    llm: LLMClient,
    cfg: SearchConfig,
    budget: Budget,
    *,
    max_tokens: int = 256,
    trace: TraceWriter | None = None,
) -> PolicyFn:
    """Create a ``PolicyFn`` backed by ``llm`` and accounted against ``budget``."""

    async def _policy(leaf: Node, k: int) -> list[str]:
        if not budget.reserve_llm_call():
            return []
        try:
            resp = await llm.complete(
                task.propose_messages(leaf.state, k),
                temperature=cfg.policy_temperature,
                max_tokens=max_tokens,
                timeout_s=cfg.per_call_timeout_s,
            )
        except LLMError:
            return []
        budget.record_tokens(resp.input_tokens + resp.output_tokens)
        if trace is not None:
            trace.log(
                "llm_call",
                role="policy",
                node_id=leaf.node_id,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cached=resp.cached,
                latency_s=resp.latency_s,
            )
        return task.parse_actions(resp.text)

    return _policy


def make_llm_critic(
    task: Task,
    llm: LLMClient,
    cfg: SearchConfig,
    budget: Budget,
    *,
    max_tokens: int = 128,
    trace: TraceWriter | None = None,
) -> ValueFn:
    """Create a ``ValueFn`` backed by ``llm`` with one retry on unparseable output (D-012)."""

    async def _critic(child: Node) -> float | None:
        for attempt in range(2):
            if not budget.reserve_llm_call():
                return None
            try:
                resp = await llm.complete(
                    task.critic_messages(child.state),
                    temperature=cfg.critic_temperature,
                    max_tokens=max_tokens,
                    timeout_s=cfg.per_call_timeout_s,
                    sample_id=attempt,
                )
            except LLMError:
                return None
            budget.record_tokens(resp.input_tokens + resp.output_tokens)
            if trace is not None:
                trace.log(
                    "llm_call",
                    role="critic",
                    node_id=child.node_id,
                    attempt=attempt,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    cached=resp.cached,
                    latency_s=resp.latency_s,
                )
            score = parse_critic_score(resp.text)
            if score is not None:
                return score
        return None

    return _critic


async def search_with_llm(
    task: Task,
    llm: LLMClient,
    cfg: SearchConfig,
    *,
    budget: Budget | None = None,
    trace: TraceWriter | None = None,
) -> SearchResult:
    """Run sequential MCTS using an ``LLMClient`` for policy and critic calls."""
    active_budget = budget or Budget(
        max_iterations=cfg.max_iterations,
        max_llm_calls=cfg.max_llm_calls,
        max_total_tokens=cfg.max_total_tokens,
        wall_clock_timeout_s=cfg.wall_clock_timeout_s,
    )
    policy_fn = make_llm_policy(task, llm, cfg, active_budget, trace=trace)
    value_fn = make_llm_critic(task, llm, cfg, active_budget, trace=trace)
    return await search(task, policy_fn, value_fn, cfg, budget=active_budget, trace=trace)
