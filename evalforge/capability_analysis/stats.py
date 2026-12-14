"""Statistical evaluation utilities: Pass@k, Wilson 95% CI, and preference accuracy."""

from __future__ import annotations

import math


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Pass@k estimator (Chen et al., 2021)."""
    if n <= 0 or k <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return round(1.0 - math.comb(n - c, k) / math.comb(n, k), 6)


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def preference_accuracy(chosen_scores: list[float], rejected_scores: list[float]) -> float:
    """Fraction of preference pairs where chosen strictly outscores rejected."""
    pairs = list(zip(chosen_scores, rejected_scores, strict=False))
    if not pairs:
        return 0.0
    wins = sum(1 for c, r in pairs if c > r)
    return round(wins / len(pairs), 4)
