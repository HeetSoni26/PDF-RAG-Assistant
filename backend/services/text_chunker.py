"""Text chunking service (Stage 2).

Splits extracted page text into overlapping ~800-character chunks.

Why chunk at all?
  Sending a whole document to the LLM for every question is slow, expensive,
  and dilutes the context. Embedding models also score short focused passages
  far better than entire documents. Small chunks = precise similarity matches.

Why overlap?
  Important ideas often straddle a chunk boundary. A 150-character overlap
  means at least one chunk contains the whole idea.

Design: a sliding window over the *words* of the whole document (each word
remembers its page), so chunks never cut a word in half and may span page
breaks. A chunk records the page of its first word (page_number) and of its
last word (page_end) — those power the source citations in the UI.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.config import CHUNK_OVERLAP, CHUNK_SIZE
from backend.services.pdf_loader import PageText


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str     # "{doc_id}_{index}" — unique across the whole store
    text: str
    page_number: int  # page of the chunk's first word (1-based)
    page_end: int     # page of the chunk's last word (>= page_number)

    def metadata(self) -> dict:
        """ChromaDB-ready metadata (simple str/int values only)."""
        return {
            "doc_id": self.doc_id,
            "page_number": self.page_number,
            "page_end": self.page_end,
        }


def chunk_pages(pages: list[PageText], doc_id: str) -> list[Chunk]:
    """Turn per-page text into overlapping, word-safe chunks."""
    # 1. Flatten to a single word stream that remembers each word's page.
    words: list[tuple[str, int]] = []
    for page in pages:
        for word in page["text"].split():
            words.append((word, page["page_number"]))

    if not words:
        return []

    chunks: list[Chunk] = []
    start = 0  # index of the first word of the chunk currently being built

    while start < len(words):
        # 2. Greedily add words while the chunk fits in CHUNK_SIZE characters
        #    (spaces included). `end > start` guarantees at least one word is
        #    always taken, so a single word longer than CHUNK_SIZE becomes
        #    its own chunk instead of looping forever.
        length = 0
        end = start
        while end < len(words):
            extra = len(words[end][0]) + (1 if end > start else 0)
            if length + extra > CHUNK_SIZE and end > start:
                break
            length += extra
            end += 1

        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_id=f"{doc_id}_{len(chunks):04d}",
                text=" ".join(w for w, _ in words[start:end]),
                page_number=words[start][1],
                page_end=words[end - 1][1],
            )
        )

        # 3. If this chunk consumed the rest of the stream, we are done —
        #    the overlap is only meaningful for a *next* chunk, and stepping
        #    back now would re-emit a phantom duplicate of the tail.
        if end == len(words):
            break

        # 4. Step forward to `end`, then back up until we have walked over
        #    ~CHUNK_OVERLAP characters — that walked-back region becomes the
        #    overlap the next chunk shares with this one. `back` never goes
        #    below start+1, so every iteration makes progress.
        back = end
        overlap_len = 0
        while back > start + 1 and overlap_len < CHUNK_OVERLAP:
            back -= 1
            overlap_len += len(words[back][0]) + 1
        start = back

    return chunks
