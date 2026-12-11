# Audit Report — Redrob AI Ranker

Audit date: 2026-12-11 · Commit audited: `eb4e2b7`

**Verified** = confirmed by reading the code or by running it. **Potential** = depends on data that wasn't available to test.

## 1. Project overview

This is a hackathon entry for the Redrob candidate-ranking challenge. It ranks about 100k candidate profiles against one job description and outputs the top 100 with a score and a reason for each. The score combines MiniLM sentence embeddings (cosine similarity, weight 0.40) with hand-written heuristics for experience, skills, recruiter signals and readiness.

## 2. Existing architecture

```
job_description.docx ─► jd_parser.load_jd
candidates.jsonl ─► load_data ─► candidate_text ─► SentenceTransformer.encode
                                                   └─► cosine_similarity (one pair at a time)
                       scoring.final_score ◄──────────┘
                       reasoning.generate_reasoning
                       ─► sort ─► output/submission.csv
app.py (Streamlit) ─► displays hard-coded results
```

Scripts are run as `python src/x.py`. Modules import each other as top-level names (`from load_data import …`), so `src` is not a package.

## 3. Current strengths

- The scoring is simple, transparent and explainable: every component and weight is visible.
- The output format follows the official spec, and the official validator is included.
- Sorting breaks ties deterministically by candidate ID.

## 4. Critical bugs

| ID | Priority | Status | Finding |
|---|---|---|---|
| RR-1 | **P1** | Verified | **`app.py` shows fabricated results.** The metrics ("100,000 candidates", "MiniLM-L6-v2") and the results table are hard-coded. The JD text box and the "Rank Candidates" button change nothing. |
| RR-2 | **P1** | Verified | **Malformed candidates crash the whole run.** `skill["name"]` raises `KeyError` if a skill has no name. If `years_of_experience` is `None`, the comparisons raise `TypeError`. If `recruiter_response_rate` is `None`, the arithmetic raises `TypeError`. One bad record aborts all 100k. |
| RR-3 | P1 | Verified | **Reasoning overstates evidence.** It prints "N years **relevant** experience", but the number is total years. It lists only skills from a hard-coded list, not skills matched against the JD. |
| RR-4 | P1 | Verified | **The skill list is hard-coded and duplicated.** `scoring.py` and `reasoning.py` each hard-code their own (different) list of 14 or 9 "important" skills. The JD is used only for the embedding, so the skill score is tuned to one specific job. |

## 5. Code quality issues

- `generate_submission.py` and `generate_submission_full.py` are identical. `rank_candidates.py` duplicates most of both.
- `embedding_ranker.py` is a scratch demo with hard-coded strings and no reusable function.
- Similarity is computed with one `cosine_similarity` call per candidate (100k Python-level calls) instead of a single vectorised matrix product.
- There are no type hints or docstrings, no CLI arguments (paths are hard-coded) and no logging.

## 6. Testing gaps

There are no tests. `src/test_reasoning.py` is a print script, not a test.

## 7. Security concerns

- `data/submission_metadata.yaml` publishes team members' personal phone number and email addresses in a public repo. This is a privacy issue, not a code vulnerability. The owner should decide whether to keep it.

## 8. Performance and scalability

- Fixed in plan: vectorise the similarity computation (`normalize` + matrix product).
- Embedding 100k texts on CPU with MiniLM is the dominant cost, as expected. Batching is already used.

## 9. Reproducibility problems

- There is no evaluation at all. The challenge data has no relevance labels in this repo, so ranking quality (Precision@K, NDCG, MRR) has never been measured. There is also no baseline (for example BM25 or embedding-only) to compare against.
- `requirements.txt` was unpinned until the docs commit and is still unconstrained.
- The full dataset is not committed (correct, given its size). `data/sample_candidates.json` contains 50 sample profiles, which is enough for tests and a smoke run.

## 10. Prioritized improvement plan

| Priority | Item |
|---|---|
| P1 | Turn `src/` into a package with clean modules: `parsing`, `text`, `embedding`, `scoring`, `ranking`, `reasoning`, `cli`. Make scoring robust to missing or malformed fields (RR-2). Extract JD skills from the JD text instead of a hard-coded list (RR-4). Make the reasoning honest (RR-3). Vectorise similarity. |
| P1 | Add a pytest suite: scoring weights, ranking order, tie-breaks, malformed records, parsing. Mock the embedding model so tests run offline. |
| P1 | Add an evaluation harness with Precision@K, Recall@K, MRR and NDCG@K, plus baselines (keyword-overlap and embedding-only). Document clearly that no labelled ground truth exists yet, and **do not report any numbers until labels exist**. |
| P1 | Make `app.py` run the real pipeline on the uploaded or sample data, or label it clearly as a static showcase (RR-1). |
| P2 | GitHub Actions, pinned dependencies, a documented ranking-bias section |

## Status after fixes

RR-1 to RR-4 are fixed, plus vectorised similarity, baselines, metrics and 52 tests. Ranking quality is **still unmeasured**: it needs a labelled evaluation set (see `docs/EVALUATION.md`). The privacy item (personal contact details in `data/submission_metadata.yaml`) is left for the owner to decide.
