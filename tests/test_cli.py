import csv
import json
import sys
from pathlib import Path

from redrob_ranker.cli import build_config, main

DATA = Path(__file__).resolve().parent.parent / "data"
sys.path.insert(0, str(DATA))


def test_rank_end_to_end_with_tfidf(tmp_path):
    out = tmp_path / "sub.csv"
    code = main(
        [
            "rank",
            "--candidates",
            str(DATA / "sample_candidates.json"),
            "--jd",
            str(DATA / "job_description.docx"),
            "--embedder",
            "tfidf",
            "--top-k",
            "10",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 10
    assert [int(r["rank"]) for r in rows] == list(range(1, 11))
    scores = [float(r["score"]) for r in rows]
    assert scores == sorted(scores, reverse=True)


def test_rank_is_deterministic(tmp_path):
    args = [
        "rank",
        "--candidates",
        str(DATA / "sample_candidates.json"),
        "--jd",
        str(DATA / "job_description.docx"),
        "--embedder",
        "tfidf",
        "--top-k",
        "50",
    ]
    main([*args, "--out", str(tmp_path / "a.csv")])
    main([*args, "--out", str(tmp_path / "b.csv")])
    assert (tmp_path / "a.csv").read_text() == (tmp_path / "b.csv").read_text()


def test_official_validator_accepts_output(tmp_path, sample_records):
    """Rank 100 synthetic ids so the output has exactly the 100 rows the spec requires."""
    from validate_submission import validate_submission

    records = []
    for i in range(100):
        r = json.loads(json.dumps(sample_records[i % 50]))
        r["candidate_id"] = f"CAND_{i:07d}"
        records.append(r)
    cands = tmp_path / "c.json"
    cands.write_text(json.dumps(records))
    out = tmp_path / "sub.csv"
    main(
        [
            "rank",
            "--candidates",
            str(cands),
            "--jd",
            str(DATA / "job_description.docx"),
            "--embedder",
            "tfidf",
            "--top-k",
            "100",
            "--out",
            str(out),
        ]
    )
    errors = validate_submission(str(out))
    assert not errors, errors


def test_legacy_skills_mode():
    config = build_config("anything", [], "legacy")
    assert "FAISS" in config.skills and config.experience_range == (5.0, 9.0)


def test_evaluate_command(tmp_path, capsys):
    labels = tmp_path / "labels.csv"
    labels.write_text("candidate_id,relevance\nCAND_0000031,2\n")
    sample = json.loads((DATA / "sample_candidates.json").read_text())
    ids = {c["candidate_id"] for c in sample}
    if "CAND_0000031" not in ids:
        first = sorted(ids)[0]
        labels.write_text(f"candidate_id,relevance\n{first},2\n")
    main(
        [
            "evaluate",
            "--candidates",
            str(DATA / "sample_candidates.json"),
            "--jd",
            str(DATA / "job_description.docx"),
            "--embedder",
            "tfidf",
            "--labels",
            str(labels),
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert set(report["results"]) == {"full_model", "similarity_only", "skill_overlap"}
    assert 0 <= report["results"]["full_model"]["mrr"] <= 1


def test_skills_file_overrides(tmp_path):
    skills = tmp_path / "skills.txt"
    skills.write_text("# required\nFAISS\n\nEmbeddings\n")
    config = build_config("Experience: 3-6 years", [], "jd", skills)
    assert config.skills == ("FAISS", "Embeddings")
    assert config.experience_range == (3.0, 6.0)
