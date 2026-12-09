"""SearchConfig dataclass, JSON loading, and validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Configuration for MCTS search and budgets.

    Defaults match ARCHITECTURE.md §5 and are starting points for dev-set tuning.
    """

    c: float = 1.414
    k: int = 3
    max_iterations: int = 30
    max_depth: int = 3
    parallel_leaves: int = 4
    max_concurrency: int = 8
    beta: float = 0.7
    prune_threshold: float = 0.1
    max_llm_calls: int = 200
    max_total_tokens: int = 100_000
    policy_temperature: float = 0.8
    critic_temperature: float = 0.0
    per_call_timeout_s: float = 30.0
    wall_clock_timeout_s: float = 120.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.c < 0.0:
            raise ValueError(f"c must be >= 0, got {self.c}")
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {self.max_iterations}")
        if self.max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {self.max_depth}")
        if self.parallel_leaves < 1:
            raise ValueError(f"parallel_leaves must be >= 1, got {self.parallel_leaves}")
        if self.max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {self.max_concurrency}")
        if not (0.0 <= self.beta <= 1.0):
            raise ValueError(f"beta must be in [0, 1], got {self.beta}")
        if not (0.0 <= self.prune_threshold <= 1.0):
            raise ValueError(f"prune_threshold must be in [0, 1], got {self.prune_threshold}")
        if self.max_llm_calls < 1:
            raise ValueError(f"max_llm_calls must be >= 1, got {self.max_llm_calls}")
        if self.max_total_tokens < 1:
            raise ValueError(f"max_total_tokens must be >= 1, got {self.max_total_tokens}")
        if self.policy_temperature < 0.0:
            raise ValueError(f"policy_temperature must be >= 0, got {self.policy_temperature}")
        if self.critic_temperature < 0.0:
            raise ValueError(f"critic_temperature must be >= 0, got {self.critic_temperature}")
        if self.per_call_timeout_s <= 0.0:
            raise ValueError(f"per_call_timeout_s must be > 0, got {self.per_call_timeout_s}")
        if self.wall_clock_timeout_s <= 0.0:
            raise ValueError(f"wall_clock_timeout_s must be > 0, got {self.wall_clock_timeout_s}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchConfig:
        """Construct a SearchConfig from a dictionary, rejecting unknown keys."""
        known_fields = {f for f in cls.__dataclass_fields__}
        unknown = set(data.keys()) - known_fields
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_json(cls, path: str | Path) -> SearchConfig:
        """Load and validate a SearchConfig from a JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Config JSON root must be an object")
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)
