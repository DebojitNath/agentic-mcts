"""Tests for Game of 24 task, validation, exact solver, and puzzle generator."""

from __future__ import annotations

from fractions import Fraction

from agentic_mcts.tasks.game24 import (
    Game24State,
    Game24Task,
    generate_puzzles,
    is_solvable,
    solve_exact,
)


def test_apply_accepts_legal_steps_and_fractions() -> None:
    task = Game24Task((3, 3, 8, 8))
    s0 = task.initial_state()

    s1 = task.apply(s0, "8 / 3 = 8/3")
    assert s1 is not None
    assert s1.numbers == (Fraction(8, 3), Fraction(3), Fraction(8))

    s2 = task.apply(s1, "3 - 8/3 = 1/3")
    assert s2 is not None
    assert s2.numbers == (Fraction(1, 3), Fraction(8))

    s3 = task.apply(s2, "8 / 1/3 = 24")
    assert s3 is not None
    assert task.is_terminal(s3) is True
    assert task.deterministic_value(s3) == 1.0
    assert task.final_check(s3) is True


def test_apply_rejects_illegal_steps() -> None:
    task = Game24Task((1, 2, 3, 4))
    s0 = task.initial_state()

    # Wrong arithmetic
    assert task.apply(s0, "1 + 2 = 4") is None
    # Missing operand
    assert task.apply(s0, "5 + 1 = 6") is None
    # Duplicate operand not in multiset
    assert task.apply(s0, "2 + 2 = 4") is None
    # Malformed string
    assert task.apply(s0, "take 1 and 2") is None

    # Divide by zero
    zero_state = Game24State(numbers=(Fraction(0), Fraction(4), Fraction(6), Fraction(1)))
    assert task.apply(zero_state, "4 / 0 = 0") is None


def test_exact_solver_agrees_with_known_puzzles() -> None:
    assert is_solvable((1, 2, 3, 4)) is True
    assert is_solvable((3, 3, 8, 8)) is True
    assert is_solvable((1, 1, 1, 1)) is False
    assert is_solvable((1, 1, 1, 2)) is False

    sol = solve_exact((1, 2, 3, 4))
    assert sol is not None
    task = Game24Task((1, 2, 3, 4))
    state = task.initial_state()
    for step in sol:
        nxt = task.apply(state, step)
        assert nxt is not None
        state = nxt
    assert task.final_check(state) is True


def test_generate_puzzles_is_deterministic() -> None:
    p1 = generate_puzzles(5, seed=123)
    p2 = generate_puzzles(5, seed=123)
    p3 = generate_puzzles(5, seed=456)

    assert p1 == p2
    assert p1 != p3
    assert len(p1) == 5
    assert all(is_solvable(p) for p in p1)


def test_parse_actions_strict_json() -> None:
    task = Game24Task((1, 2, 3, 4))
    assert task.parse_actions('["1 + 2 = 3", "3 * 4 = 12"]') == ["1 + 2 = 3", "3 * 4 = 12"]
    assert task.parse_actions('```json\n["1 + 2 = 3"]\n```') == ["1 + 2 = 3"]
    assert task.parse_actions("not json") == []
    assert task.parse_actions('{"action": "1 + 2 = 3"}') == []
    assert task.parse_actions("[1, 2, 3]") == []
