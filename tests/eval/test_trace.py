"""Tests for JSONL TraceWriter and trace schema validation."""

from __future__ import annotations

import json
from pathlib import Path

from agentic_mcts.core.config import SearchConfig
from agentic_mcts.core.mcts import search_with_llm
from agentic_mcts.eval.trace import TraceWriter, validate_trace_record
from agentic_mcts.llm.mock import MockLLMClient
from agentic_mcts.tasks.base import Message
from agentic_mcts.tasks.game24 import Game24Task


async def test_trace_lines_validate_against_schema(tmp_path: Path) -> None:
    task = Game24Task((1, 2, 3, 4))
    cfg = SearchConfig(c=1.414, k=2, max_iterations=10, max_depth=3, seed=0)

    def handler(
        messages: list[Message],
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        sample_id: int,
    ) -> str:
        user_msg = messages[-1]["content"]
        if "Propose" in user_msg:
            if "Remaining numbers: [1, 2, 3, 4]" in user_msg:
                return json.dumps(["1 + 2 = 3", "1 + 3 = 4"])
            if "Remaining numbers: [3, 3, 4]" in user_msg:
                return json.dumps(["3 + 3 = 6"])
            if "Remaining numbers: [4, 6]" in user_msg:
                return json.dumps(["4 * 6 = 24"])
            return json.dumps([])
        return json.dumps({"score": 0.9, "reason": "good"})

    trace_path = tmp_path / "run.jsonl"
    llm = MockLLMClient(handler=handler)
    with TraceWriter(trace_path, run_id="test-run") as trace:
        result = await search_with_llm(task, llm, cfg, trace=trace)

    assert result.verified is True
    lines = trace_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 4
    events = []
    for line in lines:
        record = json.loads(line)
        validate_trace_record(record)
        events.append(record["event"])

    assert events[0] == "run_start"
    assert events[-1] == "run_end"
    assert "select" in events
    assert "llm_call" in events
    assert "expand" in events
    assert "backprop" in events
