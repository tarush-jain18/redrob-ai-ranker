"""Scoring components. Every component returns a value in [0, 1]."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

# The 14 skills hard-coded in the original submission. Kept so that run can be
# reproduced with `--skills legacy`; the default derives skills from the JD.
LEGACY_SKILLS: tuple[str, ...] = (
    "Embeddings",
    "Information Retrieval",
    "Sentence Transformers",
    "FAISS",
    "Pinecone",
    "Milvus",
    "Qdrant",
    "Hugging Face Transformers",
    "Machine Learning",
    "MLOps",
    "Python",
    "Ranking",
    "Retrieval",
    "NLP",
)

DEFAULT_WEIGHTS = {
    "semantic": 0.40,
    "experience": 0.20,
    "skills": 0.15,
    "recruiter_signals": 0.15,
    "readiness": 0.10,
}


@dataclass(frozen=True)
class ScoringConfig:
    skills: tuple[str, ...] = LEGACY_SKILLS
    experience_range: tuple[float, float] = (5.0, 9.0)
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    def __post_init__(self) -> None:
        if set(self.weights) != set(DEFAULT_WEIGHTS):
            raise ValueError(f"weights must have exactly these keys: {sorted(DEFAULT_WEIGHTS)}")
        if any(w < 0 for w in self.weights.values()):
            raise ValueError("weights must be non-negative")
        if abs(sum(self.weights.values()) - 1.0) > 1e-9:
            raise ValueError(f"weights must sum to 1, got {sum(self.weights.values())}")
        low, high = self.experience_range
        if not 0 <= low <= high:
            raise ValueError("experience_range must satisfy 0 <= low <= high")


def experience_score(years: float, experience_range: tuple[float, float] = (5.0, 9.0)) -> float:
    """1.0 inside the JD's range; partial credit just outside it.

    For the default 5–9 range this reproduces the original rules:
    [5, 9] → 1.0, [4, 5) and (9, 11] → 0.8, [2, 4) → 0.5, else 0.2.
    """
    low, high = experience_range
    if low <= years <= high:
        return 1.0
    if low - 1 <= years < low or high < years <= high + 2:
        return 0.8
    if low - 3 <= years < low - 1:
        return 0.5
    return 0.2


def matched_skills(candidate: dict[str, Any], skills: Iterable[str]) -> list[str]:
    wanted = {s.lower(): s for s in skills}
    have = {skill["name"].lower() for skill in candidate.get("skills", [])}
    return [wanted[key] for key in wanted if key in have]


def skill_score(candidate: dict[str, Any], skills: Iterable[str]) -> float:
    skills = list(skills)
    if not skills:
        return 0.0
    return len(matched_skills(candidate, skills)) / len(skills)


def recruiter_signal_score(candidate: dict[str, Any]) -> float:
    signals = candidate.get("redrob_signals", {})
    return (
        signals.get("recruiter_response_rate", 0.0)
        + min(signals.get("saved_by_recruiters_30d", 0.0) / 20, 1.0)
        + min(signals.get("profile_views_received_30d", 0.0) / 500, 1.0)
    ) / 3


def readiness_score(candidate: dict[str, Any]) -> float:
    signals = candidate.get("redrob_signals", {})
    score = 0.4 if signals.get("open_to_work_flag") else 0.0
    if signals.get("notice_period_days", 999.0) <= 60:
        score += 0.3
    score += 0.3 * signals.get("interview_completion_rate", 0.0)
    return score


def score_components(candidate: dict[str, Any], semantic_similarity: float, config: ScoringConfig) -> dict[str, float]:
    return {
        "semantic": max(0.0, min(float(semantic_similarity), 1.0)),
        "experience": experience_score(candidate["profile"]["years_of_experience"], config.experience_range),
        "skills": skill_score(candidate, config.skills),
        "recruiter_signals": recruiter_signal_score(candidate),
        "readiness": readiness_score(candidate),
    }


def combine(components: dict[str, float], weights: dict[str, float]) -> float:
    return sum(weights[name] * components[name] for name in weights)
