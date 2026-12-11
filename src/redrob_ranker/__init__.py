"""Candidate ranking against a job description.

Pipeline: load candidates → build text → embed → score (semantic similarity +
structured signals) → rank → explain. See README.md for the design and
limitations.
"""

__version__ = "0.2.0"
