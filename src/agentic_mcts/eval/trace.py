"""JSONL trace writer and event schema validation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

TRACE_SCHEMA_VERSION = "1.0"

VALID_EVENTS = frozenset(
    {
        "run_start",
        "select",
        "llm_call",
        "expand",
        "evaluate",
        "backprop",
        "prune",
        "discard_child",
        "budget_stop",
        "run_end",
    }
)


def validate_trace_record(record: dict[str, Any]) -> None:
    """Validate a single decoded JSONL trace record against the v1.0 schema."""
    required = ("schema_version", "run_id", "event", "t")
    for key in required:
        if key not in record:
            raise ValueError(f"Trace record missing required key: {key!r}")
    if record["schema_version"] != TRACE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {record['schema_version']!r}")
    if not isinstance(record["run_id"], str) or not record["run_id"]:
        raise ValueError("run_id must be a non-empty string")
    if record["event"] not in VALID_EVENTS:
        raise ValueError(f"Unknown trace event: {record['event']!r}")
    if isinstance(record["t"], bool) or not isinstance(record["t"], (int, float)):
        raise ValueError(f"t must be a number, got {type(record['t'])!r}")


class TraceWriter:
    """Appends structured JSONL trace events for a single search run."""

    def __init__(self, path: str | Path, *, run_id: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self._start_t = time.monotonic()
        self._file = self.path.open("a", encoding="utf-8")

    def log(self, event: str, **fields: Any) -> dict[str, Any]:
        """Write one JSONL event line and flush immediately."""
        if event not in VALID_EVENTS:
            raise ValueError(f"Unknown trace event: {event!r}")
        record: dict[str, Any] = {
            "schema_version": TRACE_SCHEMA_VERSION,
            "run_id": self.run_id,
            "event": event,
            "t": round(time.monotonic() - self._start_t, 6),
            **fields,
        }
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()
        return record

    def close(self) -> None:
        """Close the underlying trace file."""
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
