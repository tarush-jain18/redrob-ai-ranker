"""Turning a (normalised) candidate profile into text for embedding."""

from __future__ import annotations

from typing import Any


def candidate_to_text(candidate: dict[str, Any]) -> str:
    profile = candidate.get("profile") or {}
    skills = ", ".join(skill["name"] for skill in candidate.get("skills", []))
    career = " ".join(
        f"{job.get('title', '')} at {job.get('company', '')}." for job in candidate.get("career_history", [])
    )
    parts = [
        ("Headline", profile.get("headline")),
        ("Summary", profile.get("summary")),
        ("Years of Experience", profile.get("years_of_experience")),
        ("Current Title", profile.get("current_title")),
        ("Current Company", profile.get("current_company")),
        ("Skills", skills),
        ("Career History", career),
    ]
    return "\n".join(f"{label}: {value}" for label, value in parts if value not in (None, ""))
