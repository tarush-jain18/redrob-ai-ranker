"""Text embedders and vectorised cosine similarity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def similarities(self, query: str, documents: Sequence[str]) -> np.ndarray:
        """Cosine similarity between ``query`` and each document, shape (len(documents),)."""


def cosine_similarities(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of one vector against every row of ``matrix`` (zero rows → 0)."""
    query = np.asarray(query_vector, dtype=float).ravel()
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != query.shape[0]:
        raise ValueError(f"Shape mismatch: query {query.shape}, matrix {matrix.shape}")
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    dots = matrix @ query
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = np.where(norms > 0, dots / norms, 0.0)
    return np.clip(sims, -1.0, 1.0)


class SentenceTransformerEmbedder:
    """Dense embeddings with sentence-transformers (default: all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64):
        self.name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name)
        return self._model

    def similarities(self, query: str, documents: Sequence[str]) -> np.ndarray:
        model = self._load()
        query_vector = model.encode([query])[0]
        doc_vectors = model.encode(list(documents), batch_size=self.batch_size, show_progress_bar=len(documents) > 1000)
        return cosine_similarities(query_vector, doc_vectors)


class TfidfEmbedder:
    """Lexical baseline: TF-IDF vectors fitted on the documents plus the query. Runs offline."""

    name = "tfidf"

    def similarities(self, query: str, documents: Sequence[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        matrix = vectorizer.fit_transform([query, *documents])
        # TF-IDF rows are L2-normalised, so the dot product is the cosine similarity.
        return np.asarray((matrix[1:] @ matrix[0].T).todense()).ravel()


def make_embedder(kind: str) -> Embedder:
    if kind == "minilm":
        return SentenceTransformerEmbedder()
    if kind == "tfidf":
        return TfidfEmbedder()
    raise ValueError(f"Unknown embedder {kind!r}; choose 'minilm' or 'tfidf'")
