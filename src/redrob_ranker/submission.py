"""Writing the challenge submission CSV."""

from __future__ import annotations

import csv
from pathlib import Path

from .ranking import RankedCandidate

HEADER = ["candidate_id", "rank", "score", "reasoning"]


def write_submission(ranked: list[RankedCandidate], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for item in ranked:
            writer.writerow([item.candidate_id, item.rank, round(item.score, 6), item.reasoning])
