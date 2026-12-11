import json

from redrob_ranker.data import load_candidates, normalize_candidate, parse_candidates


def test_sample_file_loads(sample_records, tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(sample_records))
    candidates, report = load_candidates(path)
    assert report.loaded == 50 and report.skipped == []
    assert all(isinstance(c["profile"]["years_of_experience"], float) for c in candidates)


def test_jsonl_skips_bad_lines(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text(
        '{"candidate_id": "CAND_0000001", "profile": {"years_of_experience": 3}}\n'
        "{not json}\n"
        "\n"
        '{"profile": {}}\n'
        '{"candidate_id": "CAND_0000001"}\n'
    )
    candidates, report = load_candidates(path)
    assert [c["candidate_id"] for c in candidates] == ["CAND_0000001"]
    reasons = [reason for _, reason in report.skipped]
    assert any("invalid JSON" in r for r in reasons)
    assert "missing candidate_id" in reasons
    assert "duplicate candidate_id" in reasons


def test_normalize_handles_missing_and_null_fields():
    """Regression (RR-2): None / missing values used to raise TypeError or KeyError."""
    raw = {
        "candidate_id": "CAND_0000002",
        "profile": {"years_of_experience": None},
        "skills": [{"name": "Python"}, {"proficiency": "expert"}, "junk", {"name": "  "}],
        "redrob_signals": {"recruiter_response_rate": None, "notice_period_days": "soon"},
    }
    c = normalize_candidate(raw)
    assert c["profile"]["years_of_experience"] == 0.0
    assert [s["name"] for s in c["skills"]] == ["Python"]
    assert c["redrob_signals"]["recruiter_response_rate"] == 0.0
    assert c["redrob_signals"]["notice_period_days"] == 999.0
    assert c["career_history"] == []


def test_signals_are_clamped():
    c = normalize_candidate(
        {"candidate_id": "X", "redrob_signals": {"recruiter_response_rate": 7, "saved_by_recruiters_30d": -3}}
    )
    assert c["redrob_signals"]["recruiter_response_rate"] == 1.0
    assert c["redrob_signals"]["saved_by_recruiters_30d"] == 0.0


def test_non_object_records_rejected():
    candidates, report = parse_candidates([None, 5, {"candidate_id": 9}, {"candidate_id": "OK", "profile": "x"}])
    assert candidates == []
    assert len(report.skipped) == 4
