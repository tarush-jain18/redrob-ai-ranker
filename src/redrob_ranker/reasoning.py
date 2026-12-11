"""Short, factual explanations for a ranked candidate."""

from __future__ import annotations

from typing import Any

from .scoring import ScoringConfig, matched_skills


def generate_reasoning(candidate: dict[str, Any], config: ScoringConfig, max_skills: int = 3) -> str:
    """Only states facts that are in the profile and used by the score."""
    reasons = []
    years = candidate["profile"]["years_of_experience"]
    low, high = config.experience_range
    if low <= years <= high:
        reasons.append(f"{years:g} years total experience (JD asks {low:g}–{high:g})")

    matched = matched_skills(candidate, config.skills)
    if matched:
        reasons.append("JD skills: " + ", ".join(matched[:max_skills]))

    signals = candidate["redrob_signals"]
    if signals.get("recruiter_response_rate", 0) > 0.8:
        reasons.append("High recruiter response rate")
    if signals.get("open_to_work_flag"):
        reasons.append("Open to work")

    return "; ".join(reasons) if reasons else "Ranked mainly on profile text similarity to the JD"
