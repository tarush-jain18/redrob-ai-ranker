"""Reproduce the original challenge submission.

Equivalent to:
    python -m redrob_ranker rank --candidates data/candidates.jsonl \
        --jd data/job_description.docx --embedder minilm --skills legacy --out output/submission.csv

Kept so existing instructions keep working; new runs should use the CLI directly.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from redrob_ranker.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(
        main(
            [
                "rank",
                "--candidates",
                "data/candidates.jsonl",
                "--jd",
                "data/job_description.docx",
                "--embedder",
                "minilm",
                "--skills",
                "legacy",
                "--out",
                "output/submission.csv",
                *sys.argv[1:],
            ]
        )
    )
