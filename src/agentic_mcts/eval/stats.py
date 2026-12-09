"""Statistical utilities: Wilson 95% confidence intervals and paired comparisons."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

Z_95 = 1.959963984540054


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Paired win/loss counts for two methods evaluated on the same items."""

    both_solved: int
    a_only: int
    b_only: int
    neither: int
    total: int


def wilson_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Compute the Wilson score confidence interval ``(low, high)`` in [0.0, 1.0]."""
    if total <= 0:
        raise ValueError(f"total must be > 0, got {total}")
    if not (0 <= successes <= total):
        raise ValueError(f"successes must be in [0, {total}], got {successes}")
    if z <= 0.0:
        raise ValueError(f"z must be > 0, got {z}")

    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return low, high


def paired_comparison(a_solved: Sequence[bool], b_solved: Sequence[bool]) -> PairedComparison:
    """Compute paired outcome counts for two boolean result sequences of equal length."""
    if len(a_solved) != len(b_solved):
        raise ValueError(f"Length mismatch: {len(a_solved)} != {len(b_solved)}")

    both = 0
    a_only = 0
    b_only = 0
    neither = 0
    for a, b in zip(a_solved, b_solved, strict=True):
        if a and b:
            both += 1
        elif a and not b:
            a_only += 1
        elif not a and b:
            b_only += 1
        else:
            neither += 1

    return PairedComparison(
        both_solved=both,
        a_only=a_only,
        b_only=b_only,
        neither=neither,
        total=len(a_solved),
    )


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Return ``(mean, sample_std)`` (or ``0.0`` std when ``len(values) < 2``)."""
    if not values:
        raise ValueError("values must be non-empty")
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, math.sqrt(var)
