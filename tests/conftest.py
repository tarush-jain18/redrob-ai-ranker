import json
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parent.parent / "data"


class FakeEmbedder:
    """Deterministic stand-in for the sentence-transformer: similarity comes from a lookup."""

    name = "fake"

    def __init__(self, by_text_substring: dict[str, float] | None = None, default: float = 0.5):
        self.by_text_substring = by_text_substring or {}
        self.default = default

    def similarities(self, query, documents):
        out = []
        for doc in documents:
            value = self.default
            for needle, sim in self.by_text_substring.items():
                if needle in doc:
                    value = sim
            out.append(value)
        return np.array(out)


def make_candidate(cid, years=6.0, skills=(), open_to_work=True, response=0.5, **profile):
    return {
        "candidate_id": cid,
        "profile": {"years_of_experience": years, "headline": f"Engineer {cid}", **profile},
        "skills": [{"name": s, "proficiency": "advanced", "endorsements": 1} for s in skills],
        "career_history": [],
        "redrob_signals": {
            "recruiter_response_rate": response,
            "saved_by_recruiters_30d": 10,
            "profile_views_received_30d": 250,
            "open_to_work_flag": open_to_work,
            "notice_period_days": 30,
            "interview_completion_rate": 0.5,
        },
    }


@pytest.fixture
def sample_records():
    return json.loads((DATA / "sample_candidates.json").read_text(encoding="utf-8"))


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()
