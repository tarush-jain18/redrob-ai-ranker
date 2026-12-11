"""Ranking metrics for graded or binary relevance labels.

``ranking`` is a list of candidate ids, best first. ``relevance`` maps id → a
non-negative grade (0 = not relevant). Ids without a label count as 0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError("k must be >= 1")


def precision_at_k(ranking: Sequence[str], relevance: Mapping[str, float], k: int) -> float:
    _check_k(k)
    top = ranking[:k]
    return sum(1 for c in top if relevance.get(c, 0) > 0) / k


def recall_at_k(ranking: Sequence[str], relevance: Mapping[str, float], k: int) -> float:
    _check_k(k)
    total = sum(1 for grade in relevance.values() if grade > 0)
    if total == 0:
        return 0.0
    return sum(1 for c in ranking[:k] if relevance.get(c, 0) > 0) / total


def mean_reciprocal_rank(ranking: Sequence[str], relevance: Mapping[str, float]) -> float:
    for position, candidate in enumerate(ranking, start=1):
        if relevance.get(candidate, 0) > 0:
            return 1.0 / position
    return 0.0


def dcg_at_k(grades: Sequence[float], k: int) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))


def ndcg_at_k(ranking: Sequence[str], relevance: Mapping[str, float], k: int) -> float:
    _check_k(k)
    ideal = dcg_at_k(sorted(relevance.values(), reverse=True), k)
    if ideal == 0:
        return 0.0
    return dcg_at_k([relevance.get(c, 0) for c in ranking], k) / ideal


def evaluate_ranking(ranking: Sequence[str], relevance: Mapping[str, float], ks: Sequence[int] = (10, 50, 100)) -> dict:
    result = {"mrr": mean_reciprocal_rank(ranking, relevance)}
    for k in ks:
        result[f"precision@{k}"] = precision_at_k(ranking, relevance, k)
        result[f"recall@{k}"] = recall_at_k(ranking, relevance, k)
        result[f"ndcg@{k}"] = ndcg_at_k(ranking, relevance, k)
    return result
