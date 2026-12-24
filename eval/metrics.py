"""Ranking metrics. Every function takes the grades of the results in ranked order."""

import math
import random


def hit(grades: list[int], k: int, relevant: int = 1) -> float:
    return float(any(g >= relevant for g in grades[:k]))


def reciprocal_rank(grades: list[int], k: int, relevant: int = 1) -> float:
    return next((1 / r for r, g in enumerate(grades[:k], 1) if g >= relevant), 0.0)


def ndcg(grades: list[int], all_grades: list[int], k: int) -> float:
    """1.0 means the best known answers are at the top, in the best order."""

    def dcg(values: list[int]) -> float:
        return sum((2**g - 1) / math.log2(r + 1) for r, g in enumerate(values[:k], 1))

    ideal = dcg(sorted(all_grades, reverse=True))
    return dcg(grades) / ideal if ideal else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap_interval(
    values: list[float], rounds: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """95% interval: how much the mean moves if we had drawn other questions."""
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]
