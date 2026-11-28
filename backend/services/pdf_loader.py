"""PDF text extraction service (Stage 2).

Opens a PDF from raw bytes and pulls out its text one page at a time.
Page-by-page extraction is what makes source citations possible later: every
chunk inherits the page number of the text it came from, so an answer can say
"Source: page 12".

We accept bytes rather than a file path because that is exactly what FastAPI
hands us for an uploaded file — and it makes the function trivial to test.

Library errors are normalised into our own exception types so the rest of the
app (and the user) never sees raw PyMuPDF internals.
"""

from __future__ import annotations

import hashlib
from typing import TypedDict

import pymupdf


class PDFExtractionError(Exception):
    """Base class for user-facing PDF problems."""


class InvalidPDFError(PDFExtractionError):
    """The bytes are not a readable PDF (wrong type, corrupt, or protected)."""


class EmptyPDFError(PDFExtractionError):
    """Valid PDF, but no extractable text — likely scanned images.
    OCR is out of scope for v1, so we stop with a clear message."""


class PageText(TypedDict):
    page_number: int  # 1-based, matching what a PDF reader shows the user
    text: str


def compute_doc_id(data: bytes) -> str:
    """Stable identity for an uploaded document.

    We hash the *content*, not the filename: re-uploading the same file keeps
    the same id (so we can replace its vectors), and two different files that
    happen to share a filename never collide.
    """
    return hashlib.sha256(data).hexdigest()[:16]


def extract_pages(data: bytes) -> list[PageText]:
    """Extract text from PDF bytes, one entry per non-empty page.

    Raises InvalidPDFError or EmptyPDFError with user-friendly messages.
    """
    if not data:
        raise InvalidPDFError("The uploaded file is empty.")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        # PyMuPDF raises several different error types for bad input
        # (corrupt xref, wrong magic bytes, truncated file...). We collapse
        # them into one domain error with a clean message.
        raise InvalidPDFError("That file could not be read as a PDF.") from exc

    try:
        if doc.needs_pass:
            raise InvalidPDFError(
                "This PDF is password-protected. Remove the password and try again."
            )

        pages: list[PageText] = []
        for page in doc:
            text = page.get_text().strip()
            if text:
                pages.append({"page_number": page.number + 1, "text": text})
    finally:
        doc.close()

    if not pages:
        raise EmptyPDFError(
            "No extractable text found — this PDF is probably scanned images. "
            "OCR is not supported in this version."
        )
    return pages
