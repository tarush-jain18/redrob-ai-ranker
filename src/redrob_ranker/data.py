"""Loading and validating candidate profiles."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class LoadReport:
    """What happened while loading a candidate file."""

    loaded: int = 0
    skipped: list[tuple[int, str]] = field(default_factory=list)  # (line/index, reason)


def _number(value: Any, default: float = 0.0) -> float:
    """Return value as a finite float, or default for None / non-numeric / NaN."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def validate_candidate(raw: Any) -> str | None:
    """Return a reason string if the record is unusable, else None."""
    if not isinstance(raw, dict):
        return "record is not an object"
    candidate_id = raw.get("candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        return "missing candidate_id"
    if raw.get("profile") is not None and not isinstance(raw.get("profile"), dict):
        return "profile is not an object"
    return None


def normalize_candidate(raw: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with safe defaults so scoring never meets None or wrong types.

    Missing sections become empty, unnamed skills are dropped, and numeric
    signals that are missing or invalid become 0 (or 999 for notice period,
    i.e. "unknown, assume long").
    """
    profile = raw.get("profile") if isinstance(raw.get("profile"), dict) else {}
    signals = raw.get("redrob_signals") if isinstance(raw.get("redrob_signals"), dict) else {}

    skills = []
    for skill in raw.get("skills") or []:
        if isinstance(skill, dict) and isinstance(skill.get("name"), str) and skill["name"].strip():
            skills.append({**skill, "name": skill["name"].strip()})

    career = [job for job in (raw.get("career_history") or []) if isinstance(job, dict)]

    return {
        **raw,
        "candidate_id": raw["candidate_id"].strip(),
        "profile": {**profile, "years_of_experience": _number(profile.get("years_of_experience"))},
        "skills": skills,
        "career_history": career,
        "redrob_signals": {
            **signals,
            "recruiter_response_rate": min(max(_number(signals.get("recruiter_response_rate")), 0.0), 1.0),
            "saved_by_recruiters_30d": max(_number(signals.get("saved_by_recruiters_30d")), 0.0),
            "profile_views_received_30d": max(_number(signals.get("profile_views_received_30d")), 0.0),
            "interview_completion_rate": min(max(_number(signals.get("interview_completion_rate")), 0.0), 1.0),
            "notice_period_days": _number(signals.get("notice_period_days"), default=999.0),
            "open_to_work_flag": bool(signals.get("open_to_work_flag", False)),
        },
    }


def parse_candidates(records: list[Any]) -> tuple[list[dict[str, Any]], LoadReport]:
    """Validate and normalise already-parsed records. Bad records are skipped and reported."""
    report = LoadReport()
    candidates = []
    seen: set[str] = set()
    for index, raw in enumerate(records):
        reason = validate_candidate(raw)
        if reason is None and raw["candidate_id"].strip() in seen:
            reason = "duplicate candidate_id"
        if reason:
            report.skipped.append((index, reason))
            continue
        candidate = normalize_candidate(raw)
        seen.add(candidate["candidate_id"])
        candidates.append(candidate)
    report.loaded = len(candidates)
    return candidates, report


def load_candidates(path: str | Path) -> tuple[list[dict[str, Any]], LoadReport]:
    """Load candidates from a JSON Lines file or a JSON array file.

    Malformed lines and invalid records are skipped and listed in the report
    instead of aborting the whole run.
    """
    path = Path(path)
    records: list[Any] = []
    parse_errors: list[tuple[int, str]] = []

    with path.open(encoding="utf-8") as handle:
        if path.suffix.lower() == ".json":
            data = json.load(handle)
            if not isinstance(data, list):
                raise ValueError(f"{path} must contain a JSON array of candidates")
            records = data
        else:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    parse_errors.append((line_number, f"invalid JSON: {exc.msg}"))

    candidates, report = parse_candidates(records)
    report.skipped = parse_errors + report.skipped
    if report.skipped:
        logger.warning("Skipped %d invalid candidate records in %s", len(report.skipped), path)
    return candidates, report
