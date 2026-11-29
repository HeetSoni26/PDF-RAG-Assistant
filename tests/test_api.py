"""Stage 5 tests: the HTTP surface.

FastAPI TestClient exercises the real endpoints end to end (with a throwaway
vector store and a stubbed LLM), proving routing, validation, error mapping,
and the upload->ask flow without needing a Groq key.
"""

import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.main import app
from backend.services import llm_service
from backend.services import vector_store as vs

client = TestClient(app)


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
            leftover = page.insert_textbox(
                pymupdf.Rect(72, 72, 540, 720), text, fontsize=11
            )
            assert leftover >= 0, "test text overflows the textbox"
    return doc.tobytes()


TRANSFORMER_TEXT = (
    "Transformer models use attention mechanisms to relate tokens. " * 12
)


def upload_pdf(data: bytes, name: str = "doc.pdf") -> dict:
    resp = client.post(
        "/upload", files={"file": (name, data, "application/pdf")}
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_health():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "model" in body  # surfaced so the UI can show a live model badge


def test_upload_rejects_non_pdf_extension():
    resp = client.post(
        "/upload", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert resp.status_code == 400


def test_upload_rejects_corrupt_pdf():
    resp = client.post(
        "/upload", files={"file": ("fake.pdf", b"definitely not a pdf", "application/pdf")}
    )
    assert resp.status_code == 400
    assert "PDF" in resp.json()["detail"]


def test_upload_rejects_empty_file():
    resp = client.post(
        "/upload", files={"file": ("empty.pdf", b"", "application/pdf")}
    )
    assert resp.status_code == 400


def test_upload_rejects_oversized_file_with_413():
    # One byte over the configured limit — the UI quotes the same 20 MB number,
    # so the API error text must state it too.
    oversized = b"x" * (config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    resp = client.post(
        "/upload", files={"file": ("big.pdf", oversized, "application/pdf")}
    )
    assert resp.status_code == 413
    assert "20 MB" in resp.json()["detail"]


def test_ask_generic_llm_failure_maps_to_502(monkeypatch):
    upload_pdf(make_pdf([TRANSFORMER_TEXT]))

    def failing_llm(question, contexts):
        raise llm_service.LLMError("Groq request failed: connection reset")

    monkeypatch.setattr(llm_service, "generate_answer", failing_llm)
    resp = client.post(
        "/ask", json={"question": "How do transformer models relate tokens?"}
    )
    assert resp.status_code == 502
    assert "connection reset" in resp.json()["detail"]


def test_ask_rate_limit_surfaces_meaningful_message(monkeypatch):
    upload_pdf(make_pdf([TRANSFORMER_TEXT]))

    def throttled_llm(question, contexts):
        raise llm_service.LLMRateLimitError(
            "Groq rate limit reached — wait a few seconds and ask again."
        )

    monkeypatch.setattr(llm_service, "generate_answer", throttled_llm)
    resp = client.post(
        "/ask", json={"question": "How do transformer models relate tokens?"}
    )
    assert resp.status_code == 502
    assert "rate limit" in resp.json()["detail"].lower()


def test_upload_valid_pdf_returns_counts_and_doc_id():
    body = upload_pdf(make_pdf([TRANSFORMER_TEXT]))
    assert body["success"] is True
    assert body["pages"] == 1
    assert body["chunks"] >= 1
    assert len(body["doc_id"]) == 16


def test_ask_ungrounded_skips_llm_and_returns_canned_answer(monkeypatch):
    upload_pdf(make_pdf([TRANSFORMER_TEXT]))

    def must_not_run(question, contexts):
        raise AssertionError("LLM must not be called below MIN_SIMILARITY")

    monkeypatch.setattr(llm_service, "generate_answer", must_not_run)
    resp = client.post("/ask", json={"question": "How do I bake chocolate cake?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "doesn't contain" in body["answer"]
    assert body["sources"] == []


def test_ask_grounded_returns_stub_answer_with_sources(monkeypatch):
    upload_pdf(make_pdf([TRANSFORMER_TEXT]))
    monkeypatch.setattr(
        llm_service, "generate_answer", lambda q, c: "STUB: attention does the work."
    )
    resp = client.post(
        "/ask", json={"question": "How do transformer models relate tokens?"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"].startswith("STUB:")
    assert body["sources"], "grounded answers must carry sources"
    assert body["sources"][0]["page_number"] == 1
    assert body["sources"][0]["snippet"]


def test_ask_validates_empty_question():
    resp = client.post("/ask", json={"question": ""})
    assert resp.status_code == 422  # Pydantic min_length guard


def test_ask_without_llm_key_maps_to_503(monkeypatch):
    upload_pdf(make_pdf([TRANSFORMER_TEXT]))
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    from backend.services import llm_service as ls

    ls._client = None  # force client re-creation without a key
    resp = client.post(
        "/ask", json={"question": "How do transformer models relate tokens?"}
    )
    assert resp.status_code == 503
    ls._client = None  # leave no poisoned singleton for other tests
