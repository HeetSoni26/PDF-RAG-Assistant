"""LLM answer generation via Groq (Stage 4) — the "G" of RAG.

Takes the retrieved chunks plus the user's question, builds a grounded prompt,
and asks the LLM to answer strictly from that context.

Design decisions worth remembering:
  - temperature 0.2: near-deterministic, factual answers over creativity.
  - The system prompt forbids answering from background knowledge; combined
    with the pipeline's similarity guard, this is our hallucination defence.
  - Errors are normalised into LLMError subclasses so the API layer can map
    them to clean HTTP responses instead of leaking SDK traces.
"""

from __future__ import annotations

from groq import Groq

from backend import config
from backend.services.vector_store import RetrievedChunk

_client: Groq | None = None

SYSTEM_PROMPT = (
    "You are a document question-answering assistant.\n"
    "Answer ONLY from the document context provided below.\n"
    "If the context does not contain the answer, reply exactly: "
    '"The document doesn\'t contain that information."\n'
    "Be concise and clear. When you use information from the context, "
    "cite the page inline as (Page N)."
)


class LLMError(Exception):
    """The LLM request failed (network, rate limit, bad response...)."""


class LLMNotConfiguredError(LLMError):
    """GROQ_API_KEY is missing — the caller should show a setup hint."""


class LLMRateLimitError(LLMError):
    """Groq returned HTTP 429 — too many requests in a short window."""


def get_client() -> Groq:
    """Create the Groq client once per process, requiring an API key."""
    global _client
    if _client is None:
        if not config.GROQ_API_KEY:
            raise LLMNotConfiguredError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        _client = Groq(api_key=config.GROQ_API_KEY)
    return _client


def _page_label(page_number: int, page_end: int) -> str:
    """One page -> 'Page 3'; a chunk spanning pages -> 'Pages 2-3'."""
    if page_end > page_number:
        return f"Pages {page_number}-{page_end}"
    return f"Page {page_number}"


def _build_context_block(contexts: list[RetrievedChunk]) -> str:
    """Format retrieved chunks as a tagged context block the LLM can cite.

    Chunks may span page breaks, so the tag carries the full page range —
    otherwise the LLM cites only a chunk's start page and the reference
    points the user to the wrong page.
    """
    return "\n\n".join(
        f"[{_page_label(c.page_number, c.page_end)}]\n{c.text}" for c in contexts
    )


def generate_answer(question: str, contexts: list[RetrievedChunk]) -> str:
    """Answer the question using only the retrieved context."""
    prompt = (
        f"Document context:\n\n{_build_context_block(contexts)}\n\n"
        f"Question: {question}"
    )
    try:
        response = get_client().chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1024,
        )
    except LLMError:
        raise
    except Exception as exc:  # normalise SDK/network errors
        text = str(exc)
        if "429" in text or "rate limit" in text.lower():
            # No automatic retry: the provider knows its own recovery window,
            # and silently re-firing requests would deepen the throttling.
            raise LLMRateLimitError(
                "Groq rate limit reached — wait a few seconds and ask again."
            ) from exc
        raise LLMError(f"Groq request failed: {exc}") from exc
    return response.choices[0].message.content or ""
