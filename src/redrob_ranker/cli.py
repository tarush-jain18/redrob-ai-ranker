"""Command-line interface.

Examples
--------
    python -m redrob_ranker rank --candidates data/candidates.jsonl --jd data/job_description.docx
    python -m redrob_ranker rank --candidates data/sample_candidates.json --embedder tfidf --top-k 10
    python -m redrob_ranker evaluate --candidates ... --jd ... --labels labels.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

from .data import load_candidates
from .embedding import make_embedder
from .jd import extract_experience_range, extract_skills, load_jd
from .metrics import evaluate_ranking
from .ranking import rank_by_similarity_only, rank_by_skill_overlap, rank_candidates
from .scoring import LEGACY_SKILLS, ScoringConfig
from .submission import write_submission

logger = logging.getLogger("redrob_ranker")


def read_skills_file(path: str | Path) -> tuple[str, ...]:
    """One skill per line; blank lines and lines starting with # are ignored."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return tuple(line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#"))


def build_config(
    jd_text: str, candidates: list[dict], skills_mode: str, skills_file: str | Path | None = None
) -> ScoringConfig:
    if skills_file:
        return ScoringConfig(skills=read_skills_file(skills_file), experience_range=extract_experience_range(jd_text))
    if skills_mode == "legacy":
        return ScoringConfig(skills=LEGACY_SKILLS, experience_range=(5.0, 9.0))
    vocabulary = {skill["name"] for c in candidates for skill in c["skills"]}
    skills = tuple(extract_skills(jd_text, vocabulary))
    if not skills:
        logger.warning("No candidate skills found in the JD; the skill component will be 0 for everyone")
    return ScoringConfig(skills=skills, experience_range=extract_experience_range(jd_text))


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--candidates", required=True, help=".jsonl or .json array of candidate profiles")
    parser.add_argument("--jd", required=True, help="job description (.docx or .txt)")
    parser.add_argument("--embedder", choices=["minilm", "tfidf"], default="minilm")
    parser.add_argument(
        "--skills",
        choices=["jd", "legacy"],
        default="jd",
        help="'jd' extracts skills from the JD; 'legacy' uses the original hard-coded list",
    )
    parser.add_argument("--skills-file", help="explicit skill list, one per line (overrides --skills)")


def cmd_rank(args: argparse.Namespace) -> int:
    candidates, report = load_candidates(args.candidates)
    if args.limit:
        candidates = candidates[: args.limit]
    jd_text = load_jd(args.jd)
    config = build_config(jd_text, candidates, args.skills, args.skills_file)
    started = time.perf_counter()
    logger.info("Loaded %d candidates (%d skipped); JD skills: %s", report.loaded, len(report.skipped), config.skills)

    ranked = rank_candidates(candidates, jd_text, make_embedder(args.embedder), config, top_k=args.top_k)
    write_submission(ranked, args.out)
    logger.info(
        "Ranked %d candidates in %.1fs; wrote %d rows to %s",
        len(candidates),
        time.perf_counter() - started,
        len(ranked),
        args.out,
    )
    return 0


def load_labels(path: str | Path) -> dict[str, float]:
    """CSV with columns candidate_id,relevance (0 = not relevant; higher = better)."""
    with Path(path).open(encoding="utf-8") as handle:
        return {row["candidate_id"]: float(row["relevance"]) for row in csv.DictReader(handle)}


def cmd_evaluate(args: argparse.Namespace) -> int:
    candidates, _ = load_candidates(args.candidates)
    jd_text = load_jd(args.jd)
    labels = load_labels(args.labels)
    config = build_config(jd_text, candidates, args.skills, args.skills_file)
    embedder = make_embedder(args.embedder)

    rankings = {
        "full_model": [r.candidate_id for r in rank_candidates(candidates, jd_text, embedder, config)],
        "similarity_only": rank_by_similarity_only(candidates, jd_text, embedder),
        "skill_overlap": rank_by_skill_overlap(candidates, config),
    }
    ks = [k for k in (10, 50, 100) if k <= len(candidates)] or [len(candidates)]
    results = {name: evaluate_ranking(ranking, labels, ks) for name, ranking in rankings.items()}
    print(json.dumps({"labelled": len(labels), "candidates": len(candidates), "results": results}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="redrob_ranker")
    sub = parser.add_subparsers(dest="command", required=True)

    rank = sub.add_parser("rank", help="rank candidates and write a submission CSV")
    _common(rank)
    rank.add_argument("--top-k", type=int, default=100)
    rank.add_argument("--out", default="output/submission.csv")
    rank.add_argument("--limit", type=int, default=None, help="only use the first N candidates (timing / smoke runs)")
    rank.set_defaults(func=cmd_rank)

    evaluate = sub.add_parser("evaluate", help="compare the model with baselines on labelled data")
    _common(evaluate)
    evaluate.add_argument("--labels", required=True, help="CSV with candidate_id,relevance")
    evaluate.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
