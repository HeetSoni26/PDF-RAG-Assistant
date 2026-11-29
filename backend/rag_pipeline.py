"""RAG pipeline orchestrator (Stage 4).

The two top-level operations of the whole application:

  ingest_pdf(data, filename)  PDF bytes -> pages -> chunks -> vectors -> store
  ask(question, doc_id)       question -> retrieve -> (guard) -> LLM -> answer

Keeping both here means the FastAPI layer only orchestrates HTTP, and every
pipeline step stays independently testable. The pipeline is framework-free:
plain bytes and dicts in and out, no FastAPI types.
"""

from __future__ import annotations

from backend import config
from backend.services import llm_service
from backend.services.embedding_service import embed_texts
from backend.services.pdf_loader import compute_doc_id, extract_pages
from backend.services.retrieval import retrieve
from backend.services.text_chunker import chunk_pages
from backend.services.vector_store import add_chunks

# The canned reply when retrieval finds nothing relevant — matches the phrase
# the LLM is instructed to use, so the UX is consistent either way.
NOT_FOUND = "The document doesn't contain that information."


def ingest_pdf(data: bytes, filename: str) -> dict:
    """Full ingestion: extract -> chunk -> embed -> persist. Raises
    InvalidPDFError / EmptyPDFError for bad documents."""
    doc_id = compute_doc_id(data)
    pages = extract_pages(data)
    chunks = chunk_pages(pages, doc_id)
    vectors = embed_texts([c.text for c in chunks])
    add_chunks(chunks, vectors, filename=filename)
    return {
        "filename": filename,
        "doc_id": doc_id,
        "pages": len(pages),
        "chunks": len(chunks),
        "success": True,
        "message": f"Ingested {len(chunks)} chunks from {len(pages)} pages.",
    }


def ask(question: str, doc_id: str | None = None) -> dict:
    """Answer a question from the stored document(s).

    Guard rail: if the best hit's similarity is below MIN_SIMILARITY, the
    document almost certainly can't answer — we return the canned "not found"
    WITHOUT calling the LLM (saves latency, tokens, and hallucination risk).
    """
    hits = retrieve(question, doc_id=doc_id)
    if not hits or hits[0].similarity < config.MIN_SIMILARITY:
        return {"answer": NOT_FOUND, "sources": [], "grounded": False}

    answer = llm_service.generate_answer(question, hits)

    # Distinct source pages, in reading order, with a short snippet each.
    seen: dict[int, dict] = {}
    for hit in hits:
        seen.setdefault(
            hit.page_number,
            {
                "page_number": hit.page_number,
                "page_end": hit.page_end,
                "similarity": hit.similarity,
                "snippet": hit.text[:150].strip(),
            },
        )
    sources = [seen[page] for page in sorted(seen)]
    return {"answer": answer, "sources": sources, "grounded": True}
