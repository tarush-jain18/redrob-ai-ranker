# Changelog

## 0.2.0 — Unreleased

### Changed
- Code reorganised into the `redrob_ranker` package (`data`, `jd`, `text`, `embedding`, `scoring`, `ranking`, `reasoning`, `metrics`, `submission`, `cli`) with a `redrob-rank` command. `src/generate_submission_full.py` still reproduces the original submission.
- The skill list now comes from the JD by default (`--skills jd`); the original hard-coded list is available as `--skills legacy`, and its scores match the original code exactly (tested).
- The experience band is read from the JD ("5–9 years") instead of being fixed.
- Reasoning only states facts used by the score ("N years **total** experience (JD asks 5–9)", "JD skills: …"), instead of "relevant experience".
- Similarity is computed with one vectorised matrix product instead of one call per candidate.

### Fixed
- One malformed candidate (missing skill name, `null` experience or signals, bad JSON line) no longer crashes the whole run; invalid records are skipped and reported.
- `app.py` no longer displays hard-coded results; it runs the real pipeline on uploaded or sample data.

### Added
- TF-IDF baseline embedder (offline), similarity-only and skill-overlap baselines, ranking metrics (P@K, R@K, MRR, NDCG@K) and an `evaluate` command. No quality numbers are reported because no relevance labels exist yet (see `docs/EVALUATION.md`).
- `--skills-file`, `--limit`, weight validation, 52 tests, ruff, GitHub Actions, `pyproject.toml`.

### Removed
- Duplicate scripts (`generate_submission.py` = `generate_submission_full.py`, `rank_candidates.py`), the scratch demo `embedding_ranker.py` and the print script `test_reasoning.py`; `benchmark_1000.py` is replaced by `--limit 1000`.
