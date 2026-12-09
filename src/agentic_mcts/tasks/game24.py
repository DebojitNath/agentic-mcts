"""Game of 24 task, exact solver (for puzzle generation/tests only), and prompts."""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from fractions import Fraction

from agentic_mcts.tasks.base import Message

POLICY_PROMPT_VERSION = "game24-policy-v1"
CRITIC_PROMPT_VERSION = "game24-critic-v1"

_NUM_RE = r"-?\d+(?:/\d+)?"
_ACTION_RE = re.compile(rf"^\s*({_NUM_RE})\s*([+\-*/])\s*({_NUM_RE})\s*=\s*({_NUM_RE})\s*$")


@dataclass(frozen=True, slots=True)
class Game24State:
    """Immutable, hashable state for Game of 24."""

    numbers: tuple[Fraction, ...]
    history: tuple[str, ...] = ()


def _format_num(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _parse_fraction(token: str) -> Fraction | None:
    try:
        return Fraction(token)
    except (ValueError, ZeroDivisionError):
        return None


def _strip_code_fence(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return text


def parse_critic_score(raw: str) -> float | None:
    """Parse critic JSON ``{"score": <0..1>, "reason": ...}`` strictly."""
    cleaned = _strip_code_fence(raw)
    try:
        data = json.loads(cleaned)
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


def solve_exact(numbers: tuple[Fraction | int, ...], target: int = 24) -> list[str] | None:
    """Exact brute-force solver for Game of 24.

    Used ONLY for puzzle generation and tests — never inside MCTS search (D-002).
    """
    fracs = tuple(Fraction(n) for n in numbers)
    target_frac = Fraction(target)

    def _dfs(rem: tuple[Fraction, ...]) -> list[str] | None:
        if len(rem) == 1:
            return [] if rem[0] == target_frac else None
        n = len(rem)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                a, b = rem[i], rem[j]
                rest = [rem[m] for m in range(n) if m != i and m != j]
                ops: list[tuple[str, Fraction]] = [
                    ("+", a + b),
                    ("-", a - b),
                    ("*", a * b),
                ]
                if b != 0:
                    ops.append(("/", a / b))
                for op, res in ops:
                    sub = _dfs(tuple(rest + [res]))
                    if sub is not None:
                        step = f"{_format_num(a)} {op} {_format_num(b)} = {_format_num(res)}"
                        return [step] + sub
        return None

    return _dfs(fracs)


def is_solvable(numbers: tuple[int, ...], target: int = 24) -> bool:
    """Return True if ``numbers`` can reach ``target`` with +, -, *, /."""
    return solve_exact(numbers, target=target) is not None


def generate_puzzles(count: int, seed: int) -> list[tuple[int, int, int, int]]:
    """Deterministically sample ``count`` distinct solvable 4-card Game of 24 puzzles."""
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    rng = random.Random(seed)
    puzzles: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    while len(puzzles) < count:
        candidate = tuple(sorted(rng.randint(1, 13) for _ in range(4)))
        assert len(candidate) == 4
        if candidate in seen:
            continue
        if is_solvable(candidate):
            seen.add(candidate)
            puzzles.append(candidate)
    return puzzles


class Game24Task:
    """Game of 24 planning task implementing the ``Task`` protocol."""

    name = "game24"
    max_depth = 3

    def __init__(self, numbers: tuple[int, int, int, int]) -> None:
        if len(numbers) != 4:
            raise ValueError(f"Game of 24 requires 4 numbers, got {len(numbers)}")
        self._initial = tuple(Fraction(n) for n in numbers)

    def initial_state(self) -> Game24State:
        return Game24State(numbers=self._initial, history=())

    def is_terminal(self, state: Game24State) -> bool:
        return len(state.numbers) <= 1

    def apply(self, state: Game24State, action: str) -> Game24State | None:
        """Validate ``a op b = c`` against ``state.numbers`` and exact arithmetic."""
        match = _ACTION_RE.match(action)
        if match is None:
            return None
        a_str, op, b_str, c_str = match.groups()
        a = _parse_fraction(a_str)
        b = _parse_fraction(b_str)
        c = _parse_fraction(c_str)
        if a is None or b is None or c is None:
            return None

        remaining = list(state.numbers)
        try:
            remaining.remove(a)
            remaining.remove(b)
        except ValueError:
            return None

        if op == "+":
            expected = a + b
        elif op == "-":
            expected = a - b
        elif op == "*":
            expected = a * b
        elif op == "/":
            if b == 0:
                return None
            expected = a / b
        else:
            return None

        if expected != c:
            return None

        remaining.append(expected)
        canonical_step = f"{_format_num(a)} {op} {_format_num(b)} = {_format_num(expected)}"
        return Game24State(
            numbers=tuple(sorted(remaining)),
            history=state.history + (canonical_step,),
        )

    def propose_messages(self, state: Game24State, k: int) -> list[Message]:
        nums_str = ", ".join(_format_num(n) for n in state.numbers)
        history_str = "; ".join(state.history) if state.history else "none"
        return [
            {
                "role": "system",
                "content": (
                    "You are playing the Game of 24. In each step, pick EXACTLY TWO numbers "
                    "from Remaining numbers and combine them with +, -, *, or /.\n"
                    'Each action MUST be a single binary operation "a op b = c" with no '
                    "parentheses and no extra numbers.\n"
                    'Example for [2, 4, 6]: ["2 + 4 = 6", "4 * 6 = 24", "6 - 2 = 4"].\n'
                    "Output ONLY a JSON array of strings."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Remaining numbers: [{nums_str}]\n"
                    f"Previous steps: {history_str}\n"
                    f"Propose {k} distinct valid single-step actions using only two numbers "
                    f"from [{nums_str}] as a JSON array of {k} strings."
                ),
            },
        ]

    def parse_actions(self, raw: str) -> list[str]:
        """Strictly parse a JSON array of candidate action strings."""
        cleaned = _strip_code_fence(raw)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            return []
        if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
            return []
        return [item.strip() for item in data if item.strip()]

    def critic_messages(self, state: Game24State) -> list[Message]:
        nums_str = ", ".join(_format_num(n) for n in state.numbers)
        history_str = "; ".join(state.history) if state.history else "none"
        return [
            {
                "role": "system",
                "content": (
                    "Evaluate how promising the remaining Game of 24 numbers are for reaching 24. "
                    'Output ONLY JSON: {"score": <float in 0..1>, "reason": "<short>"}.'
                ),
            },
            {
                "role": "user",
                "content": f"Remaining numbers: [{nums_str}]\nSteps taken: {history_str}",
            },
        ]

    def deterministic_value(self, state: Game24State) -> float | None:
        if not self.is_terminal(state):
            return None
        return 1.0 if state.numbers[0] == Fraction(24) else 0.0

    def final_check(self, state: Game24State) -> bool:
        return len(state.numbers) == 1 and state.numbers[0] == Fraction(24)

    def render(self, state: Game24State) -> str:
        nums_str = ", ".join(_format_num(n) for n in state.numbers)
        if not state.history:
            return f"[{nums_str}]"
        return f"[{nums_str}] via ({'; '.join(state.history)})"
