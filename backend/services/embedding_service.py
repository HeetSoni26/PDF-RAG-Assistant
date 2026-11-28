"""Embedding service (Stage 3).

Converts text into 384-dimensional vectors with all-MiniLM-L6-v2, running
locally on CPU. The SAME model must embed both document chunks and user
questions — text from two different models lives in different vector spaces
and cannot be compared.

The model is a lazy process-wide singleton: the first call loads (or, on the
very first run, downloads) it; every later call reuses the same instance.
"""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

from backend.config import EMBEDDING_MODEL

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """Return the shared embedding model, loading it on first use."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-encode texts into normalized 384-dim vectors.

    Normalization places every vector on the unit sphere, which makes cosine
    similarity a plain dot product and keeps distance scores comparable
    across documents.
    """
    if not texts:
        return []
    model = get_model()
    vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()
