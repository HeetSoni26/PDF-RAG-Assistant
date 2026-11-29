"""Tests for the full pipeline wiring.

The LLM boundary is stubbed (monkeypatched) so tests are fast, free, and
deterministic. We are verifying our own wiring: ingest math, the similarity
guard, source assembly, and that the LLM is only called when it should be.
"""

import pymupdf
import pytest

from backend import config
from backend import rag_pipeline as pipeline
from backend.services import llm_service
from backend.services import vector_store as vs
from backend.services.pdf_loader import EmptyPDFError, InvalidPDFError


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    vs._reset()
    yield vs
    vs._reset()


def make_pdf(page_texts: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            # insert_textbox WRAPS long text. (insert_text silently drops
            # anything past the page width; real PDFs wrap, fixtures must too.)
            leftover = page.insert_textbox(
                pymupdf.Rect(72, 72, 540, 720), text, fontsize=11
            )
            assert leftover >= 0, "test text overflows the textbox"
    return doc.tobytes()


TRANSFORMER_PAGE = "Transformer models use attention mechanisms to relate tokens. " * 12
RAM_PAGE = "Random access memory is volatile and loses data when powered off. " * 12


def test_ingest_returns_counts_and_fills_store():
    result = pipeline.ingest_pdf(make_pdf([TRANSFORMER_PAGE, RAM_PAGE]), "doc.pdf")
    assert result["success"] is True
    assert result["pages"] == 2
    assert result["chunks"] >= 2
    assert vs.count() == result["chunks"]


def test_ingest_reupload_does_not_double_store():
    data = make_pdf([TRANSFORMER_PAGE])
    pipeline.ingest_pdf(data, "doc.pdf")
    n = vs.count()
    pipeline.ingest_pdf(data, "doc.pdf")
    assert vs.count() == n


def test_ingest_rejects_bad_documents():
    with pytest.raises(InvalidPDFError):
        pipeline.ingest_pdf(b"not a pdf", "x.pdf")
    with pytest.raises(EmptyPDFError):
        pipeline.ingest_pdf(make_pdf(["", ""]), "scanned.pdf")


def test_ungrounded_question_skips_llm_entirely(monkeypatch):
    pipeline.ingest_pdf(make_pdf([TRANSFORMER_PAGE, RAM_PAGE]), "doc.pdf")

    def must_not_run(question, contexts):
        raise AssertionError("LLM must not be called below MIN_SIMILARITY")

    monkeypatch.setattr(llm_service, "generate_answer", must_not_run)
    result = pipeline.ask("What is the recipe for chocolate cake?")
    assert result["answer"] == pipeline.NOT_FOUND
    assert result["sources"] == []
    assert result["grounded"] is False


def test_grounded_question_calls_llm_and_assembles_sources(monkeypatch):
    pipeline.ingest_pdf(make_pdf([TRANSFORMER_PAGE, RAM_PAGE]), "doc.pdf")
    seen_calls = []

    def stub(question, contexts):
        seen_calls.append(question)
        assert len(contexts) <= config.TOP_K
        assert any("attention" in c.text for c in contexts)
        return "STUB: transformers use attention."

    monkeypatch.setattr(llm_service, "generate_answer", stub)
    result = pipeline.ask("How do transformer models relate tokens?")
    assert seen_calls == ["How do transformer models relate tokens?"]
    assert result["answer"].startswith("STUB:")
    assert result["grounded"] is True
    pages = [s["page_number"] for s in result["sources"]]
    assert pages == sorted(set(pages))          # distinct, reading order
    assert all(s["snippet"] for s in result["sources"])


def test_sources_carry_page_ranges_and_similarity(monkeypatch):
    # Two short pages, ingested as one document: the grounding question must
    # return sources with complete provenance (start page, end page, score).
    pipeline.ingest_pdf(
        make_pdf(
            [
                "Attention mechanisms relate tokens across the sequence. " * 8,
                "Feed-forward layers transform each position independently. " * 8,
            ]
        ),
        "doc.pdf",
    )
    monkeypatch.setattr(llm_service, "generate_answer", lambda q, c: "STUB")
    result = pipeline.ask("How does attention relate tokens?")
    assert result["grounded"] is True
    assert result["sources"], "grounded answers must carry sources"
    for source in result["sources"]:
        assert source["page_number"] >= 1
        assert source["page_end"] >= source["page_number"]
        assert 0.0 <= source["similarity"] <= 1.0
        assert source["snippet"]


def test_ask_on_empty_store_needs_no_llm(monkeypatch):
    monkeypatch.setattr(llm_service, "generate_answer", lambda *a: "X")
    result = pipeline.ask("anything at all")
    assert result["grounded"] is False
    assert result["sources"] == []
