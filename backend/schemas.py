"""API contract models (Pydantic).

These define the exact shape of requests and responses exchanged between the
FastAPI backend and the Streamlit frontend. Pydantic validates them at runtime,
so a malformed request is rejected with a clear 422 before it ever reaches the
pipeline.
"""

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Returned after a successful (or failed) PDF upload/ingest."""

    filename: str
    doc_id: str  # content-hash identity — the frontend sends this back on /ask
    pages: int = 0
    chunks: int = 0
    success: bool
    message: str = ""


class QueryRequest(BaseModel):
    """Body sent by the frontend when the user asks a question.

    doc_id scopes the search to one document; omit it to search all ingested
    documents at once.
    """

    question: str = Field(..., min_length=1)
    doc_id: str | None = None


class SourceRef(BaseModel):
    """One source citation shown under an answer."""

    page_number: int
    page_end: int | None = None  # set when the chunk spans to a later page
    similarity: float | None = None  # cosine similarity of the retrieved chunk
    snippet: str  # short excerpt of the retrieved chunk


class QueryResponse(BaseModel):
    """Answer + where it came from."""

    answer: str
    sources: list[SourceRef] = []
