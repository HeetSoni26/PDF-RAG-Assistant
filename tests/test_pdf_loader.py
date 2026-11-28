"""Tests for PDF extraction (Stage 2).

The fixture PDFs are generated on the fly with PyMuPDF itself, so the suite
is fully self-contained: deterministic, no binary blobs committed to git.
"""

import pytest
import pymupdf

from backend.services.pdf_loader import (
    EmptyPDFError,
    InvalidPDFError,
    compute_doc_id,
    extract_pages,
)

# Page 3 is intentionally empty — in a real PDF that's what a scanned or
# image-only page looks like to the text extractor.
PAGE_TEXTS = [
    "Alpha page: artificial intelligence is the study of intelligent agents.",
    "Bravo page: machine learning is a subset of artificial intelligence.",
    "",
    "Delta page: transformers use attention mechanisms.",
]


def make_pdf(page_texts: list[str], password: str | None = None) -> bytes:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if password:
        return doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw=password,
        )
    return doc.tobytes()


def test_extracts_pages_with_1_based_numbers():
    pages = extract_pages(make_pdf(PAGE_TEXTS))
    # Page 3 is empty, so only pages 1, 2, 4 come back — with real page numbers.
    assert [p["page_number"] for p in pages] == [1, 2, 4]
    assert "machine learning" in pages[1]["text"]


def test_doc_id_is_stable_per_bytes_and_content_sensitive():
    data = make_pdf(PAGE_TEXTS)
    assert compute_doc_id(data) == compute_doc_id(data)  # stable for same bytes
    assert compute_doc_id(data) != compute_doc_id(make_pdf(["other content"]))


def test_rejects_non_pdf_bytes():
    with pytest.raises(InvalidPDFError):
        extract_pages(b"this is definitely not a pdf at all")


def test_rejects_empty_upload():
    with pytest.raises(InvalidPDFError):
        extract_pages(b"")


def test_rejects_password_protected_pdf():
    with pytest.raises(InvalidPDFError, match="password"):
        extract_pages(make_pdf(PAGE_TEXTS, password="secret"))


def test_scanned_pdf_raises_empty_error():
    # Two pages, no text on either — the "scanned document" scenario.
    with pytest.raises(EmptyPDFError, match="OCR"):
        extract_pages(make_pdf(["", ""]))
