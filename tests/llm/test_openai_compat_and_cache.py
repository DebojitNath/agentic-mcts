"""Offline tests for OpenAICompatClient (local fake HTTP server), RetryingLLMClient, and cache."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from agentic_mcts.core.budget import Budget
from agentic_mcts.llm.base import LLMBadResponse, LLMRateLimit, LLMTimeout
from agentic_mcts.llm.cache import CachedLLMClient
from agentic_mcts.llm.mock import MockLLMClient
from agentic_mcts.llm.openai_compat import OpenAICompatClient, RetryingLLMClient


class _FakeHandler(BaseHTTPRequestHandler):
    mode: str = "ok"
    delay_s: float = 0.0

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        if self.delay_s > 0:
            time.sleep(self.delay_s)

        if self.mode == "429":
            self.send_response(429)
            self.end_headers()
            self.wfile.write(b"rate limited")
            return
        if self.mode == "bad_json":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{not valid json")
            return
        if self.mode == "missing_choices":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"id": "123"}')
            return

        body = json.dumps(
            {
                "choices": [{"message": {"content": "hello world"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


def _start_fake_server(mode: str, delay_s: float = 0.0) -> tuple[ThreadingHTTPServer, str]:
    class Handler(_FakeHandler):
        pass

    Handler.mode = mode
    Handler.delay_s = delay_s
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1"


async def test_openai_compat_client_ok_against_local_server() -> None:
    server, base_url = _start_fake_server("ok")
    client = OpenAICompatClient(model="test-model", base_url=base_url)
    try:
        resp = await client.complete(
            [{"role": "user", "content": "hi"}],
            temperature=0.0,
            max_tokens=16,
            timeout_s=2.0,
        )
        assert resp.text == "hello world"
        assert resp.input_tokens == 12
        assert resp.output_tokens == 3
        assert resp.cached is False
    finally:
        await client.aclose()
        server.shutdown()
        server.server_close()


async def test_openai_compat_client_raises_on_429_bad_json_and_timeout() -> None:
    for mode, exc_type in [
        ("429", LLMRateLimit),
        ("bad_json", LLMBadResponse),
        ("missing_choices", LLMBadResponse),
    ]:
        server, base_url = _start_fake_server(mode)
        client = OpenAICompatClient(model="test-model", base_url=base_url)
        try:
            with pytest.raises(exc_type):
                await client.complete(
                    [{"role": "user", "content": "hi"}],
                    temperature=0.0,
                    max_tokens=16,
                    timeout_s=2.0,
                )
        finally:
            await client.aclose()
            server.shutdown()
            server.server_close()

    server, base_url = _start_fake_server("ok", delay_s=0.3)
    client = OpenAICompatClient(model="test-model", base_url=base_url)
    try:
        with pytest.raises(LLMTimeout):
            await client.complete(
                [{"role": "user", "content": "hi"}],
                temperature=0.0,
                max_tokens=16,
                timeout_s=0.05,
            )
    finally:
        await client.aclose()
        server.shutdown()
        server.server_close()


async def test_retrying_client_retries_and_counts_against_budget() -> None:
    async def no_sleep(_: float) -> None:
        return None

    budget = Budget(
        max_iterations=10,
        max_llm_calls=5,
        max_total_tokens=1000,
        wall_clock_timeout_s=60.0,
        clock=lambda: 0.0,
    )
    mock = MockLLMClient(
        responses=[
            LLMRateLimit("429"),
            LLMTimeout("timeout"),
            "recovered",
        ]
    )
    retrying = RetryingLLMClient(mock, max_attempts=3, budget=budget, sleep_fn=no_sleep)
    assert budget.reserve_llm_call() is True
    resp = await retrying.complete(
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=16,
        timeout_s=1.0,
    )
    assert resp.text == "recovered"
    assert len(mock.calls) == 3
    assert budget.llm_calls == 3


async def test_cache_hits_on_identical_key_and_misses_on_sample_id(tmp_path: Path) -> None:
    mock = MockLLMClient(responses=["first", "second"])
    cached = CachedLLMClient(mock, cache_dir=tmp_path, model="test-model")
    msgs = [{"role": "user", "content": "prompt"}]

    r1 = await cached.complete(msgs, temperature=0.8, max_tokens=64, timeout_s=5.0, sample_id=0)
    r2 = await cached.complete(msgs, temperature=0.8, max_tokens=64, timeout_s=5.0, sample_id=0)
    r3 = await cached.complete(msgs, temperature=0.8, max_tokens=64, timeout_s=5.0, sample_id=1)

    assert r1.text == "first" and r1.cached is False
    assert r2.text == "first" and r2.cached is True
    assert r3.text == "second" and r3.cached is False
    assert len(mock.calls) == 2
