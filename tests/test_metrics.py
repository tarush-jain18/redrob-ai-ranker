import math

import pytest

from redrob_ranker.metrics import (
    evaluate_ranking,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

RANKING = ["a", "b", "c", "d", "e"]
LABELS = {"b": 1, "d": 1, "z": 1}  # "z" is relevant but never ranked


def test_precision_and_recall():
    assert precision_at_k(RANKING, LABELS, 2) == 0.5
    assert precision_at_k(RANKING, LABELS, 5) == 0.4
    assert recall_at_k(RANKING, LABELS, 5) == pytest.approx(2 / 3)
    assert recall_at_k(RANKING, {}, 5) == 0.0


def test_mrr():
    assert mean_reciprocal_rank(RANKING, LABELS) == 0.5
    assert mean_reciprocal_rank(RANKING, {"a": 1}) == 1.0
    assert mean_reciprocal_rank(RANKING, {}) == 0.0


def test_ndcg_perfect_and_hand_computed():
    graded = {"a": 3, "b": 2, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], graded, 3) == pytest.approx(1.0)
    # ranking b, a: DCG = (2^2-1)/log2(2) + (2^3-1)/log2(3); IDCG = 7/1 + 3/log2(3)
    expected = (3 + 7 / math.log2(3)) / (7 + 3 / math.log2(3))
    assert ndcg_at_k(["b", "a", "c"], graded, 3) == pytest.approx(expected)
    assert ndcg_at_k(["x"], {}, 1) == 0.0


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(RANKING, LABELS, 0)


def test_evaluate_ranking_keys():
    result = evaluate_ranking(RANKING, LABELS, ks=(1, 5))
    assert set(result) == {"mrr", "precision@1", "recall@1", "ndcg@1", "precision@5", "recall@5", "ndcg@5"}
