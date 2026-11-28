"""ChromaDB vector store (Stage 3).

Persists chunk embeddings together with their text and metadata in a local
ChromaDB directory, so the index survives application restarts and grows
document by document.

Responsibilities:
  - add_chunks(): store one document's vectors (replace-on-reupload)
  - query():      nearest-neighbour lookup for a question vector
  - count():      total stored chunks (health checks, tests)

Config values are read at call time (not import time) so tests can redirect
persistence to a throwaway directory.
"""

from __future__ import annotations

from dataclasses import dataclass

import chromadb
from chromadb.config import Settings

from backend import config
from backend.services.text_chunker import Chunk

_client = None
_collection = None


@dataclass(frozen=True)
class RetrievedChunk:
    """One search hit — text plus provenance, ready for UI or LLM context."""

    text: str
    page_number: int
    page_end: int
    filename: str
    doc_id: str
    similarity: float  # cosine similarity in [0, 1]; 1 = identical


def get_collection():
    """Open the persistent collection once per process."""
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(
            path=config.CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        # cosine space: smaller distance == more similar
        # (distance = 1 - cosine_similarity)
        _collection = _client.get_or_create_collection(
            name=config.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def add_chunks(
    chunks: list[Chunk], embeddings: list[list[float]], filename: str
) -> None:
    """Store a document's chunks + vectors, replacing any previous version."""
    col = get_collection()
    if not chunks:
        return
    doc_id = chunks[0].doc_id
    # Replace-on-reupload: wipe this document's old vectors first, so
    # re-uploading the same PDF never doubles its chunks in the store.
    col.delete(where={"doc_id": doc_id})
    col.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embeddings,
        metadatas=[{**c.metadata(), "filename": filename} for c in chunks],
    )


def query(
    query_embedding: list[float],
    top_k: int | None = None,
    doc_id: str | None = None,
) -> list[RetrievedChunk]:
    """Return the chunks nearest to a question vector, best-first."""
    if top_k is None:
        top_k = config.TOP_K
    res = get_collection().query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where={"doc_id": doc_id} if doc_id else None,
        include=["documents", "metadatas", "distances"],
    )
    hits: list[RetrievedChunk] = []
    for text, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append(
            RetrievedChunk(
                text=text,
                page_number=meta["page_number"],
                page_end=meta["page_end"],
                filename=meta.get("filename", ""),
                doc_id=meta["doc_id"],
                similarity=round(1.0 - dist, 4),
            )
        )
    return hits


def count() -> int:
    """Total chunks currently in the store."""
    return get_collection().count()


def _reset() -> None:
    """Drop the cached client/collection. Test isolation only."""
    global _client, _collection
    _client = None
    _collection = None
