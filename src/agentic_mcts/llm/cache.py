"""On-disk response cache wrapper for LLMClient."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from agentic_mcts.llm.base import LLMClient, LLMResponse
from agentic_mcts.tasks.base import Message


def compute_cache_key(
    *,
    model: str,
    messages: list[Message],
    temperature: float,
    max_tokens: int,
    sample_id: int,
) -> str:
    """Compute a deterministic SHA-256 cache key per ARCHITECTURE.md §2."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "sample_id": sample_id,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class CachedLLMClient:
    """On-disk JSON response cache wrapping any ``LLMClient``."""

    def __init__(self, inner: LLMClient, *, cache_dir: str | Path, model: str) -> None:
        self._inner = inner
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = model

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        sample_id: int = 0,
    ) -> LLMResponse:
        """Return cached response if present; otherwise call ``inner`` and persist."""
        key = compute_cache_key(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            sample_id=sample_id,
        )
        path = self._cache_dir / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(
                text=str(data["text"]),
                input_tokens=int(data["input_tokens"]),
                output_tokens=int(data["output_tokens"]),
                cached=True,
                latency_s=0.0,
            )

        resp = await self._inner.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            sample_id=sample_id,
        )
        record = {
            "text": resp.text,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "latency_s": resp.latency_s,
        }
        path.write_text(json.dumps(record), encoding="utf-8")
        return resp
