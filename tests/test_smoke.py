"""Smoke test for Phase 0 package setup."""

from __future__ import annotations

import agentic_mcts


def test_package_imports() -> None:
    assert agentic_mcts.__version__ == "0.1.0"
