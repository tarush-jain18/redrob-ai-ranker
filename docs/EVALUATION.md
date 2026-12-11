# Evaluating the ranker

## What exists

- `redrob_ranker.metrics`: Precision@K, Recall@K, MRR and NDCG@K (graded relevance, exponential gain). Unit-tested against hand-computed values.
- `redrob-rank evaluate`: runs the full model and two baselines on the same candidates and prints the metrics as JSON.
  - **similarity_only**: text similarity, no structured signals.
  - **skill_overlap**: share of JD skills listed, no text model.

## What is missing: labels

The repository contains no relevance judgements, so no quality numbers can be reported. To produce honest ones:

1. **Sample** 150–200 candidates stratified across the score range, not only the top 100, so that the metrics can detect relevant candidates the model missed.
2. **Label blind.** A person who has not seen the model's scores grades each candidate 0–3 against the JD (3 = strong fit, 0 = not a fit). Write the rubric down first.
3. **Split** the labels into a tuning half and a held-out half. Change weights or skill lists only by looking at the tuning half; report on the held-out half once.
4. **Report** NDCG@10/50, Precision@10 and MRR for the full model and both baselines, with the number of labelled candidates. With a few hundred labels the differences between methods will have wide uncertainty; bootstrap confidence intervals (resample candidates) are a cheap way to show that.
5. **Check bias**: compare score distributions across groups available in the data (e.g. location, current company size) to see whether signals such as recruiter response rate shift rankings for reasons unrelated to fit.

Label file format:

```csv
candidate_id,relevance
CAND_0000031,3
CAND_0000002,0
```
