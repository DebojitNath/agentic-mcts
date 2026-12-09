"""End-to-end offline tests wiring Game24Task, MockLLMClient, and sequential MCTS."""

from __future__ import annotations

import json

from agentic_mcts.core.config import SearchConfig
from agentic_mcts.core.mcts import search_with_llm
from agentic_mcts.llm.mock import MockLLMClient
from agentic_mcts.tasks.base import Message
from agentic_mcts.tasks.game24 import Game24Task


def _is_policy_prompt(messages: list[Message]) -> bool:
    return "Propose" in messages[-1]["content"]


async def test_mock_driven_search_solves_game24_and_drops_illegal_actions() -> None:
    task = Game24Task((1, 2, 3, 4))
    cfg = SearchConfig(c=1.414, k=3, max_iterations=10, max_depth=3, seed=0)

    def handler(
        messages: list[Message],
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        sample_id: int,
    ) -> str:
        user_msg = messages[-1]["content"]
        if _is_policy_prompt(messages):
            if "Remaining numbers: [1, 2, 3, 4]" in user_msg:
                # Includes an illegal action ("9 + 9 = 18") and wrong math ("1 + 2 = 5")
                return json.dumps(["1 + 2 = 3", "9 + 9 = 18", "1 + 2 = 5"])
            if "Remaining numbers: [3, 3, 4]" in user_msg:
                return json.dumps(["3 + 3 = 6", "3 * 4 = 12"])
            if "Remaining numbers: [4, 6]" in user_msg:
                return json.dumps(["4 * 6 = 24"])
            return json.dumps([])
        # Critic prompt
        return json.dumps({"score": 0.9, "reason": "promising"})

    llm = MockLLMClient(handler=handler)
    result = await search_with_llm(task, llm, cfg)

    assert result.verified is True
    assert result.stop_reason == "solved"
    assert task.final_check(result.best_state) is True
    assert [n.action for n in result.best_path[1:]] == ["1 + 2 = 3", "3 + 3 = 6", "4 * 6 = 24"]


async def test_unparseable_critic_discards_child_after_one_retry() -> None:
    task = Game24Task((1, 2, 3, 4))
    cfg = SearchConfig(c=1.414, k=2, max_iterations=1, max_depth=3, seed=0)

    critic_calls_for_bad_child = 0

    def handler(
        messages: list[Message],
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        sample_id: int,
    ) -> str:
        nonlocal critic_calls_for_bad_child
        user_msg = messages[-1]["content"]
        if _is_policy_prompt(messages):
            return json.dumps(["1 + 2 = 3", "2 + 3 = 5"])
        if "Remaining numbers: [3, 3, 4]" in user_msg:
            critic_calls_for_bad_child += 1
            return "not valid json at all"
        return json.dumps({"score": 0.7, "reason": "ok"})

    llm = MockLLMClient(handler=handler)
    result = await search_with_llm(task, llm, cfg)

    # Bad child ("1 + 2 = 3" -> [3, 3, 4]) was retried once (2 critic calls) and discarded.
    assert critic_calls_for_bad_child == 2
    assert len(result.root.children) == 1
    assert result.root.children[0].action == "2 + 3 = 5"
