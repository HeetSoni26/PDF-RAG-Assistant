"""Tests for chunking (Stage 2): window math, word integrity, overlap, page
attribution, and pathological-input safety. Pure text in, chunks out — no PDFs
needed, so these run instantly.
"""

from backend.services.text_chunker import chunk_pages


def pages_from(texts: list[str]) -> list[dict]:
    """Build loader-shaped pages (1-based page numbers) from plain strings."""
    return [{"page_number": i + 1, "text": t} for i, t in enumerate(texts)]


def test_short_document_is_a_single_chunk():
    chunks = chunk_pages(pages_from(["hello world"]), doc_id="d")
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"
    assert (chunks[0].page_number, chunks[0].page_end) == (1, 1)


def test_consecutive_chunks_share_overlap_text():
    text = " ".join(f"word{i}" for i in range(400))  # ~2KB → several chunks
    chunks = chunk_pages(pages_from([text]), doc_id="d")
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:]):
        # The overlap guarantee: where chunk b begins must occur verbatim
        # inside chunk a (the shared region is word-identical on both sides).
        assert b.text[:60] in a.text


def test_no_word_is_ever_cut_in_half():
    text = " ".join(f"token{i}" for i in range(500))
    chunks = chunk_pages(pages_from([text]), doc_id="d")
    vocab = set(text.split())
    for c in chunks:
        assert set(c.text.split()) <= vocab  # only whole, original words


def test_page_attribution_across_page_breaks():
    page1 = " ".join(f"alpha{i}" for i in range(200))  # spans several chunks
    page2 = "beta filler " * 30
    chunks = chunk_pages(pages_from([page1, page2]), doc_id="d")

    assert chunks[0].page_number == 1
    assert all(c.page_end >= c.page_number for c in chunks)
    # Every chunk touching page-2 words must end on page 2...
    assert all(c.page_end == 2 for c in chunks if "beta" in c.text)
    # ...and pure page-1 chunks must start on page 1.
    assert all(c.page_number == 1 for c in chunks if "beta" not in c.text)
    # No phantom duplicates: every chunk's text must be unique.
    assert len({c.text for c in chunks}) == len(chunks)


def test_chunk_can_span_three_or_more_pages():
    # Three short pages: together under CHUNK_SIZE, so one chunk covers all
    # three and must report the full page range, not just its start page.
    pages = pages_from(
        [
            "alpha topic begins on the first page",
            "beta topic continues on the second page",
            "gamma topic ends on the third page",
        ]
    )
    chunks = chunk_pages(pages, doc_id="d")
    assert len(chunks) == 1
    assert chunks[0].page_number == 1
    assert chunks[0].page_end == 3


def test_whitespace_pages_produce_no_chunks():
    assert chunk_pages(pages_from(["   ", "\n\t"]), doc_id="d") == []


def test_giant_single_word_becomes_its_own_chunk():
    # A single "word" longer than CHUNK_SIZE must not cause an infinite loop
    # or disappear — it is emitted alone.
    monster = "x" * 5000
    chunks = chunk_pages(pages_from([monster + " tail"]), doc_id="d")
    assert chunks[0].text == monster
    assert len(chunks) == 2


def test_chunk_ids_are_unique_and_prefixed_with_doc_id():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_pages(pages_from([text]), doc_id="abc123")
    ids = [c.chunk_id for c in chunks]
    assert len(set(ids)) == len(ids)
    assert all(i.startswith("abc123_") for i in ids)
