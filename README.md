# Redrob AI Ranker — Intelligent Candidate Discovery & Ranking

Team **Starkitects**' entry for the Redrob *Intelligent Candidate Discovery & Ranking Challenge*: given a job description and a pool of ~100,000 candidate profiles, return the top 100 candidates with a score and a human-readable reason for each.

## Approach

1. **Parse the JD** from `job_description.docx`.
2. **Flatten each candidate** (profile, career history, education, skills, Redrob signals) into a text description.
3. **Embed** the JD and every candidate with `sentence-transformers/all-MiniLM-L6-v2` and compute cosine similarity.
4. **Blend** semantic similarity with structured signals:

   | Component | Weight |
   |---|---|
   | Semantic similarity (JD ↔ candidate) | 0.40 |
   | Relevant experience | 0.20 |
   | Skill match | 0.15 |
   | Recruiter signals (e.g. response rate) | 0.15 |
   | Readiness (e.g. open to work) | 0.10 |

5. **Explain** each pick with a short generated reason, e.g. *"7.8 years relevant experience; Strong skills in Embeddings, Information Retrieval, Sentence Transformers; Open to work"*.
6. **Write** the top 100 to `submission.csv` (`candidate_id, rank, score, reasoning`) and check it with the official validator.

## Tech stack

Python · sentence-transformers (MiniLM-L6-v2) · scikit-learn · python-docx · pandas · Streamlit

## Project structure

```
redrob-ai-ranker/
├── src/
│   ├── load_data.py               # read candidates JSONL
│   ├── jd_parser.py               # read JD from .docx
│   ├── candidate_text.py          # candidate → text
│   ├── embedding_ranker.py        # embeddings + cosine similarity
│   ├── scoring.py                 # weighted final score
│   ├── reasoning.py               # per-candidate explanation
│   ├── rank_candidates.py
│   ├── generate_submission.py     # top-100 submission
│   ├── generate_submission_full.py
│   └── benchmark_1000.py          # timing on 1,000 candidates
├── data/
│   ├── candidate_schema.json, sample_candidates.json
│   ├── job_description.docx, submission_spec.docx, redrob_signals_doc.docx
│   ├── sample_submission.csv, submission_metadata.yaml
│   └── validate_submission.py     # official format checker
├── app.py                         # Streamlit showcase of the results
└── submission.csv                 # final top-100 submission
```

## Getting started

```bash
git clone https://github.com/tarush-jain18/redrob-ai-ranker.git
cd redrob-ai-ranker
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The full candidate pool (`data/candidates.jsonl`) is not committed because of its size. Put the challenge file there, then run from the repo root:

```bash
mkdir -p output
python src/generate_submission_full.py     # writes output/submission.csv
python data/validate_submission.py output/submission.csv
```

Try it on a small slice first:

```bash
python src/benchmark_1000.py
```

### Streamlit showcase

```bash
streamlit run app.py
```

`app.py` is a presentation view: it shows the pre-computed top candidates from the final run rather than re-ranking live.

## Team Starkitects

- [Tarush Jain](https://github.com/tarush-jain18) — AI/ML Engineer
- [Tanishka Singh](https://github.com/Tanscode24) — Data Engineer
- Aashi Sharma — Backend Developer
- Manya Singh — Frontend Developer

## License

[MIT](LICENSE)
