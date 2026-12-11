import numpy as np
import pytest
from conftest import FakeEmbedder, make_candidate

from redrob_ranker.data import normalize_candidate
from redrob_ranker.embedding import TfidfEmbedder, cosine_similarities
from redrob_ranker.ranking import rank_by_skill_overlap, rank_candidates
from redrob_ranker.reasoning import generate_reasoning
from redrob_ranker.scoring import (
    DEFAULT_WEIGHTS,
    LEGACY_SKILLS,
    ScoringConfig,
    combine,
    experience_score,
    readiness_score,
    recruiter_signal_score,
    score_components,
    skill_score,
)


def C(*args, **kwargs):
    return normalize_candidate(make_candidate(*args, **kwargs))


@pytest.mark.parametrize(
    "years,expected",
    [
        (0, 0.2),
        (1.9, 0.2),
        (2, 0.5),
        (3.9, 0.5),
        (4, 0.8),
        (4.9, 0.8),
        (5, 1.0),
        (9, 1.0),
        (9.1, 0.8),
        (11, 0.8),
        (11.1, 0.2),
    ],
)
def test_experience_score_matches_original_rules(years, expected):
    assert experience_score(years, (5, 9)) == expected


def test_default_weights_sum_to_one():
    assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "weights",
    [{"semantic": 1.0}, {**DEFAULT_WEIGHTS, "semantic": 0.5}, {**DEFAULT_WEIGHTS, "semantic": -0.4, "skills": 0.95}],
)
def test_invalid_weights_rejected(weights):
    with pytest.raises(ValueError):
        ScoringConfig(weights=weights)


def test_component_ranges():
    c = C("A", years=6, skills=["Python", "NLP"])
    comps = score_components(c, 0.7, ScoringConfig())
    assert all(0.0 <= v <= 1.0 for v in comps.values())
    assert comps["skills"] == pytest.approx(2 / len(LEGACY_SKILLS))


def test_semantic_component_is_clamped():
    c = C("A")
    assert score_components(c, 1.7, ScoringConfig())["semantic"] == 1.0
    assert score_components(c, -0.2, ScoringConfig())["semantic"] == 0.0


def test_skill_score_case_insensitive_and_empty_list():
    c = C("A", skills=["python", "nlp"])
    assert skill_score(c, ["Python", "NLP", "FAISS", "Ranking"]) == 0.5
    assert skill_score(c, []) == 0.0


def test_signal_scores():
    strong = C("A", response=1.0)
    strong["redrob_signals"].update(saved_by_recruiters_30d=40, profile_views_received_30d=1000)
    assert recruiter_signal_score(strong) == 1.0
    cold = C("B", open_to_work=False, response=0.0)
    cold["redrob_signals"].update(notice_period_days=90, interview_completion_rate=0.0)
    assert readiness_score(cold) == 0.0


def test_combine_uses_weights():
    comps = {k: 1.0 for k in DEFAULT_WEIGHTS}
    assert combine(comps, DEFAULT_WEIGHTS) == pytest.approx(1.0)
    comps["semantic"] = 0.0
    assert combine(comps, DEFAULT_WEIGHTS) == pytest.approx(0.6)


def test_ranking_order_and_ties():
    candidates = [C("CAND_3"), C("CAND_1"), C("CAND_2", years=1)]
    ranked = rank_candidates(candidates, "jd", FakeEmbedder(), ScoringConfig())
    # CAND_1 and CAND_3 tie exactly; the tie is broken by id. CAND_2 has less experience.
    assert [r.candidate_id for r in ranked] == ["CAND_1", "CAND_3", "CAND_2"]
    assert [r.rank for r in ranked] == [1, 2, 3]
    assert ranked[0].score == ranked[1].score > ranked[2].score


def test_semantic_similarity_changes_order():
    candidates = [C("A"), C("B")]
    embedder = FakeEmbedder({"Engineer B": 0.9, "Engineer A": 0.1})
    assert [r.candidate_id for r in rank_candidates(candidates, "jd", embedder)] == ["B", "A"]


def test_top_k_and_empty_input():
    candidates = [C(f"C{i}") for i in range(5)]
    assert len(rank_candidates(candidates, "jd", FakeEmbedder(), top_k=2)) == 2
    assert rank_candidates([], "jd", FakeEmbedder()) == []
    with pytest.raises(ValueError):
        rank_candidates(candidates, "jd", FakeEmbedder(), top_k=0)


def test_embedder_length_mismatch_detected():
    class Broken:
        name = "broken"

        def similarities(self, query, documents):
            return np.array([0.5])

    with pytest.raises(ValueError):
        rank_candidates([C("A"), C("B")], "jd", Broken())


def test_ranking_robust_to_malformed_records(sample_records):
    """Regression (RR-2): one bad record used to abort the whole run."""
    from redrob_ranker.data import parse_candidates

    records = sample_records + [
        {"candidate_id": "CAND_9999999", "profile": {"years_of_experience": None}, "skills": [{}]}
    ]
    candidates, _ = parse_candidates(records)
    ranked = rank_candidates(candidates, "machine learning engineer", FakeEmbedder())
    assert len(ranked) == 51


def test_reasoning_is_factual():
    """Regression (RR-3): reasoning claimed 'relevant' experience and used a different skill list."""
    config = ScoringConfig(skills=("Python", "FAISS"), experience_range=(5, 9))
    text = generate_reasoning(C("A", years=7, skills=["FAISS", "Java"]), config)
    assert "7 years total experience (JD asks 5–9)" in text
    assert "JD skills: FAISS" in text
    assert "relevant" not in text
    assert generate_reasoning(C("B", years=1, open_to_work=False, response=0.1), config) == (
        "Ranked mainly on profile text similarity to the JD"
    )


def test_skill_overlap_baseline():
    config = ScoringConfig(skills=("Python", "NLP"))
    candidates = [C("A", skills=["Python"]), C("B", skills=["Python", "NLP"]), C("C")]
    assert rank_by_skill_overlap(candidates, config) == ["B", "A", "C"]


def test_cosine_similarities_vectorised():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    sims = cosine_similarities(np.array([1.0, 0.0]), matrix)
    assert sims == pytest.approx([1.0, 0.0, 1 / np.sqrt(2), 0.0])
    with pytest.raises(ValueError):
        cosine_similarities(np.array([1.0, 0.0, 0.0]), matrix)


def test_tfidf_baseline_prefers_lexical_overlap():
    sims = TfidfEmbedder().similarities(
        "retrieval ranking embeddings engineer",
        ["embeddings and retrieval for ranking", "accounting and payroll", ""],
    )
    assert sims[0] > sims[1] >= 0
    assert sims[2] == 0


# Scores produced by the ORIGINAL src/scoring.py (before the refactor) for the
# first three sample candidates at semantic similarity 0.5. Legacy mode must
# reproduce them so the submitted ranking stays reproducible.
ORIGINAL_SCORES = {"CAND_0000001": 0.5420285714285714, "CAND_0000002": 0.3688, "CAND_0000003": 0.2989}


def test_legacy_mode_reproduces_original_scores(sample_records):
    from redrob_ranker.data import parse_candidates

    candidates, _ = parse_candidates(sample_records[:3])
    config = ScoringConfig()  # legacy skills, 5–9 years, original weights
    for c in candidates:
        score = combine(score_components(c, 0.5, config), config.weights)
        assert score == pytest.approx(ORIGINAL_SCORES[c["candidate_id"]], abs=1e-12)


def test_sentence_transformer_embedder_uses_model(monkeypatch):
    from redrob_ranker.embedding import SentenceTransformerEmbedder

    class FakeModel:
        def encode(self, texts, **kwargs):
            return np.array([[1.0, 0.0] if "match" in t else [0.0, 1.0] for t in texts])

    embedder = SentenceTransformerEmbedder()
    monkeypatch.setattr(embedder, "_model", FakeModel())
    assert list(embedder.similarities("match", ["match here", "other"])) == pytest.approx([1.0, 0.0])
