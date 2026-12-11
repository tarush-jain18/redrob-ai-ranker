"""Job-description parsing: text, required skills and experience range."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path


def load_jd(path: str | Path) -> str:
    """Read a job description from .docx or plain text."""
    path = Path(path)
    if path.suffix.lower() == ".docx":
        from docx import Document

        return "\n".join(paragraph.text for paragraph in Document(str(path)).paragraphs)
    return path.read_text(encoding="utf-8")


def _skill_pattern(skill: str) -> re.Pattern[str]:
    # Word-ish boundaries that also work for names like "C++", "Node.js", "gRPC".
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(skill) + r"(?![A-Za-z0-9])", re.IGNORECASE)


def extract_skills(jd_text: str, vocabulary: Iterable[str]) -> list[str]:
    """Skills from ``vocabulary`` that are mentioned in the JD (case-insensitive).

    The vocabulary is normally every skill name that appears in the candidate
    pool, so the JD decides which skills matter instead of a hard-coded list.
    """
    found = {skill for skill in vocabulary if skill and _skill_pattern(skill).search(jd_text)}
    return sorted(found, key=str.lower)


_RANGE = re.compile(r"(\d{1,2})\s*(?:–|-|to)\s*(\d{1,2})\s*\+?\s*years", re.IGNORECASE)


def extract_experience_range(jd_text: str, default: tuple[float, float] = (5.0, 9.0)) -> tuple[float, float]:
    """First "X–Y years" range in the JD, else ``default``."""
    match = _RANGE.search(jd_text)
    if not match:
        return default
    low, high = sorted((float(match.group(1)), float(match.group(2))))
    return low, high
