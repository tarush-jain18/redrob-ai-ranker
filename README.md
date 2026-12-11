# Redrob AI Ranker — Intelligent Candidate Discovery & Ranking

Team **Starkitects**' entry for the Redrob *Intelligent Candidate Discovery & Ranking Challenge*: given a job description and a pool of ~100,000 candidate profiles, return the top 100 candidates with a score and a short reason for each.

## Approach

1. **Load and validate** candidates (`.jsonl` or JSON array). Malformed lines, records without an id and duplicates are skipped and reported; missing or invalid fields get safe defaults.
2. **Parse the JD** (`.docx` or text): the text itself, the skills it mentions (matched against every skill name in the candidate pool), and its experience range (e.g. "5–9 years").
3. **Text similarity** between the JD and each candidate's profile text: `all-MiniLM-L6-v2` sentence embeddings (default) or a TF-IDF baseline that runs offline. Similarity is computed with one vectorised matrix product.
4. **Blend** with structured signals. Every component is in [0, 1]:

   | Component | Weight | What it measures |
   |---|---|---|
   | Semantic similarity | 0.40 | JD ↔ profile text |
   | Experience | 0.20 | 1.0 inside the JD's range, partial credit just outside |
   | Skills | 0.15 | share of JD skills the candidate lists |
   | Recruiter signals | 0.15 | response rate, saves, profile views |
   | Readiness | 0.10 | open to work, notice ≤ 60 days, interview completion |

5. **Rank** by score (ties broken by candidate id), keep the top K, and **explain** each pick using only facts the score used, e.g. *"6.9 years total experience (JD asks 5–9); JD skills: LoRA, Milvus, NLP; Open to work"*.

`--skills legacy` reproduces the original submission's scoring (the 14 hard-coded skills); a test checks it matches the original code's scores exactly.

## Project structure

```
src/redrob_ranker/
├── data.py        # load + validate + normalise candidates
├── jd.py          # JD text, skill extraction, experience range
├── text.py        # candidate → text
├── embedding.py   # MiniLM / TF-IDF embedders, vectorised cosine similarity
├── scoring.py     # components, weights (validated), legacy skill list
├── ranking.py     # ranking + baselines (similarity-only, skill-overlap)
├── reasoning.py   # factual per-candidate explanation
├── metrics.py     # Precision@K, Recall@K, MRR, NDCG@K
├── submission.py  # CSV writer (challenge format)
└── cli.py         # `rank` and `evaluate` commands
src/generate_submission_full.py   # reproduces the original submission
app.py                            # Streamlit demo running the real pipeline
data/                             # schema, 50 sample profiles, JD, spec, official validator
tests/                            # 52 pytest tests (offline)
```

## Getting started

Requires Python 3.10+.

```bash
git clone https://github.com/tarush-jain18/redrob-ai-ranker.git
cd redrob-ai-ranker
python -m venv venv && source venv/bin/activate
pip install -e ".[embeddings,app,dev]"
```

### Rank

```bash
# quick offline run on the 50 bundled profiles
redrob-rank rank --candidates data/sample_candidates.json --jd data/job_description.docx \
    --embedder tfidf --top-k 5 --out output/sample.csv

# full challenge run (put the challenge file at data/candidates.jsonl; it is not committed)
redrob-rank rank --candidates data/candidates.jsonl --jd data/job_description.docx --out output/submission.csv
python data/validate_submission.py output/submission.csv
```

Options: `--embedder minilm|tfidf`, `--skills jd|legacy`, `--skills-file my_skills.txt` (one skill per line), `--top-k N`, `--limit N` (first N candidates, for timing).

Example output (TF-IDF, sample data):

```
candidate_id,rank,score,reasoning
CAND_0000031,1,0.508626,"6 years total experience (JD asks 5–9); JD skills: Embeddings, FAISS, Marketing; High recruiter response rate; Open to work"
CAND_0000001,2,0.38691,"6.9 years total experience (JD asks 5–9); JD skills: LoRA, Milvus, NLP; Open to work"
```

### Demo app

```bash
streamlit run app.py
```

Upload a candidates file or use the samples, edit the JD and rank. Every number on the page comes from the run.

## Evaluation

```bash
redrob-rank evaluate --candidates ... --jd ... --labels labels.csv   # CSV: candidate_id,relevance
```

This reports MRR, Precision@K, Recall@K and NDCG@K for the full model and two baselines (similarity only, skill overlap).

**No ranking-quality numbers are reported here.** The challenge data in this repository has no relevance labels, so there is nothing to measure against yet. A meaningful evaluation needs a labelled set (e.g. 100–200 candidates graded 0–3 by someone who has not seen the model's ranking), split so that weights are not tuned on the same labels used for reporting. See [docs/EVALUATION.md](docs/EVALUATION.md).

## Running tests

```bash
ruff check . && ruff format --check .
pytest --cov=redrob_ranker
```

52 offline tests (a fake embedder stands in for MiniLM) cover loading and malformed records, JD parsing, each scoring component and weight validation, ranking order and ties, reasoning, the metrics (hand-computed NDCG), the CLI end to end, the official validator accepting the output, and legacy-score reproduction. GitHub Actions runs lint and tests on every push.

## Limitations and bias

- **Skill extraction is naive.** Any candidate skill *mentioned* in the JD counts as required. The Redrob JD mentions "Marketing Manager" as an example of a *bad* fit, yet "Marketing" is extracted as a skill. Use `--skills-file` for a curated list.
- **Signals can encode bias.** Recruiter response rate, saves and profile views reflect past recruiter behaviour, which can favour already-visible candidates and disadvantage people with non-traditional backgrounds. Readiness rewards short notice periods.
- **Years of experience is total, not relevant**; the score cannot tell relevant experience from unrelated work.
- **Weights are hand-set**, not learned, and have not been validated against hiring outcomes.
- The text model sees only the profile text; it cannot verify claims.

The ranking should support, not replace, a recruiter's judgement.

## Team Starkitects

- [Tarush Jain](https://github.com/tarush-jain18) — AI/ML Engineer
- [Tanishka Singh](https://github.com/Tanscode24) — Data Engineer
- Aashi Sharma — Backend Developer
- Manya Singh — Frontend Developer

## License

[MIT](LICENSE)
