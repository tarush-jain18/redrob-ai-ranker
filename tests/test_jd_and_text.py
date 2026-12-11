from pathlib import Path

from redrob_ranker.jd import extract_experience_range, extract_skills, load_jd
from redrob_ranker.text import candidate_to_text

DATA = Path(__file__).resolve().parent.parent / "data"


def test_extract_skills_is_case_insensitive_and_bounded():
    jd = "We use python, Node.js and C++ daily. Experience with gRPC helps. Javadoc not needed."
    vocab = ["Python", "Node.js", "C++", "gRPC", "Java", "Go"]
    assert extract_skills(jd, vocab) == ["C++", "gRPC", "Node.js", "Python"]


def test_extract_skills_empty():
    assert extract_skills("", ["Python"]) == []
    assert extract_skills("Python", []) == []


def test_experience_range():
    assert extract_experience_range("Experience Required: 5–9 years") == (5.0, 9.0)
    assert extract_experience_range("needs 3-6 years of work") == (3.0, 6.0)
    assert extract_experience_range("10 to 4 years") == (4.0, 10.0)
    assert extract_experience_range("no range here", default=(1.0, 2.0)) == (1.0, 2.0)


def test_real_jd_parses():
    text = load_jd(DATA / "job_description.docx")
    assert "Senior AI Engineer" in text
    assert extract_experience_range(text) == (5.0, 9.0)
    assert {"Embeddings", "LLMs"} & set(extract_skills(text, ["Embeddings", "LLMs", "Photoshop"]))
    assert "Photoshop" not in extract_skills(text, ["Photoshop"])


def test_candidate_text_skips_empty_fields():
    text = candidate_to_text(
        {"profile": {"headline": "ML Engineer", "summary": None}, "skills": [{"name": "NLP"}], "career_history": []}
    )
    assert "Headline: ML Engineer" in text
    assert "Summary" not in text
    assert "Skills: NLP" in text
