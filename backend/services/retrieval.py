"""Retrieval layer (Stage 3) — the "R" of RAG.

Glue between the user's question and the vector store:
  1. embed the question with the SAME model that embedded the chunks
  2. ask ChromaDB for the nearest neighbours
  3. return ready-to-use hits (text + page refs + similarity)

Deliberately thin: the "how do we search" decision lives in exactly one
place, and swapping the search strategy later (reranking, hybrid search)
would not touch the callers.
"""

from __future__ import annotations

from backend import config
from backend.services import vector_store
from backend.services.embedding_service import embed_texts
from backend.services.vector_store import RetrievedChunk


def retrieve(
    question: str,
    top_k: int | None = None,
    doc_id: str | None = None,
) -> list[RetrievedChunk]:
    """Find the most relevant chunks for a question, best-first."""
    if top_k is None:
        top_k = config.TOP_K
    question_vec = embed_texts([question])[0]
    return vector_store.query(question_vec, top_k=top_k, doc_id=doc_id)
