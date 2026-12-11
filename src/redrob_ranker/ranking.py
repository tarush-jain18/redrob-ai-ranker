"""Ranking candidates and simple baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .embedding import Embedder
from .reasoning import generate_reasoning
from .scoring import ScoringConfig, combine, score_components, skill_score
from .text import candidate_to_text


@dataclass
class RankedCandidate:
    candidate_id: str
    rank: int
    score: float
    components: dict[str, float]
    reasoning: str


def _order(ids: list[str], scores: np.ndarray) -> list[int]:
    """Indices sorted by score descending, ties broken by candidate_id ascending."""
    return sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))


def rank_candidates(
    candidates: list[dict[str, Any]],
    jd_text: str,
    embedder: Embedder,
    config: ScoringConfig | None = None,
    top_k: int | None = None,
) -> list[RankedCandidate]:
    """Score every candidate and return them best-first (optionally the top ``top_k``)."""
    config = config or ScoringConfig()
    if not candidates:
        return []
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be >= 1")

    similarities = embedder.similarities(jd_text, [candidate_to_text(c) for c in candidates])
    if len(similarities) != len(candidates):
        raise ValueError("Embedder returned the wrong number of similarities")

    components = [score_components(c, s, config) for c, s in zip(candidates, similarities, strict=True)]
    scores = np.array([combine(comp, config.weights) for comp in components])
    ids = [c["candidate_id"] for c in candidates]
    order = _order(ids, scores)[: top_k or len(candidates)]

    return [
        RankedCandidate(
            candidate_id=ids[i],
            rank=rank,
            score=float(scores[i]),
            components=components[i],
            reasoning=generate_reasoning(candidates[i], config),
        )
        for rank, i in enumerate(order, start=1)
    ]


def rank_by_skill_overlap(candidates: list[dict[str, Any]], config: ScoringConfig) -> list[str]:
    """Baseline: order by share of JD skills the candidate lists."""
    ids = [c["candidate_id"] for c in candidates]
    scores = np.array([skill_score(c, config.skills) for c in candidates])
    return [ids[i] for i in _order(ids, scores)]


def rank_by_similarity_only(candidates: list[dict[str, Any]], jd_text: str, embedder: Embedder) -> list[str]:
    """Baseline: order by text similarity alone (no structured signals)."""
    ids = [c["candidate_id"] for c in candidates]
    scores = embedder.similarities(jd_text, [candidate_to_text(c) for c in candidates])
    return [ids[i] for i in _order(ids, np.asarray(scores))]
