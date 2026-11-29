"""Tests for embeddings, the vector store, retrieval, and persistence.

These hit the real embedding model (cached locally after the first download)
and a throwaway ChromaDB directory per test; nothing leaks into chroma_db/.
"""

import pytest

from backend import config
from backend.services import vector_store as vs
from backend.services.embedding_service import embed_texts
from backend.services.text_chunker import chunk_pages


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """A fresh vector store pointing at a temp directory per test."""
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    vs._reset()
    yield vs
    vs._reset()


def pages_from(texts: list[str]) -> list[dict]:
    return [{"page_number": i + 1, "text": t} for i, t in enumerate(texts)]


# One page per topic, each ~500 chars → one chunk per page (pages 1/2/3).
FAKE_DOC = pages_from(
    [
        "The transformer architecture uses attention to process token relationships. " * 6,
        "Random access memory volatility means RAM loses contents when powered off. " * 6,
        "Chromadb stores document embeddings for similarity search retrieval. " * 6,
    ]
)


def ingest(store, doc_id: str = "testdoc") -> int:
    chunks = chunk_pages(FAKE_DOC, doc_id=doc_id)
    vectors = embed_texts([c.text for c in chunks])
    store.add_chunks(chunks, vectors, filename="fake.pdf")
    return len(chunks)


# --- embeddings -------------------------------------------------------------


def test_vectors_are_normalized_and_correctly_sized():
    vecs = embed_texts(["hello world", "goodbye world"])
    assert len(vecs) == 2
    assert len(vecs[0]) == config.EMBEDDING_DIM
    norm = sum(x * x for x in vecs[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-3


def test_similar_text_scores_higher_than_unrelated():
    a = embed_texts(["A neural network learns patterns from training data."])[0]
    b = embed_texts(["Machine learning models are trained on datasets."])[0]
    c = embed_texts(["I enjoy cooking pasta on weekend evenings."])[0]
    dot = lambda u, v: sum(x * y for x, y in zip(u, v))
    assert dot(a, b) > dot(a, c)


# --- store + retrieval ------------------------------------------------------


def test_store_then_retrieve_hits_right_page(store):
    n = ingest(store)
    assert store.count() == n

    hits = vs.query(embed_texts(["how does attention work in transformers?"])[0], top_k=3)
    assert hits, "expected at least one hit"
    assert "attention" in hits[0].text
    assert hits[0].page_number == 1
    assert hits[0].similarity >= hits[-1].similarity  # best-first ordering
    assert 0.0 <= hits[0].similarity <= 1.0


def test_reupload_replaces_previous_vectors(store):
    ingest(store, doc_id="dup")
    n_first = store.count()
    ingest(store, doc_id="dup")  # same doc_id uploaded again
    assert store.count() == n_first  # replaced, not doubled


def test_doc_filter_isolates_documents(store):
    ingest(store, doc_id="docA")
    ingest(store, doc_id="docB")
    hits = vs.query(
        embed_texts(["attention in transformers"])[0], top_k=10, doc_id="docB"
    )
    assert hits
    assert all(h.doc_id == "docB" for h in hits)


def test_persistence_survives_client_reset(store):
    """Re-opening the same directory (the in-process stand-in for an app
    restart) must still find the stored vectors."""
    ingest(store, doc_id="persist")
    store._reset()  # forget cached client/collection
    hits = vs.query(embed_texts(["RAM volatility when powered off"])[0], top_k=2)
    assert hits
    assert "RAM" in hits[0].text
    assert hits[0].page_number == 2
