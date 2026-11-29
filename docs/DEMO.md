# Live demonstration script — PDF RAG Assistant

A three-minute walkthrough of the complete RAG flow. Every step below reflects
the actual interface (dark "Lumen" UI, document sidebar, chat with source
cards). Nothing here requires anything beyond the standard setup in the README.

---

## Prerequisites (check the night before)

1. `GROQ_API_KEY` set in `.env` (copy of `.env.example` with a real key).
2. Both servers start cleanly:
   - Terminal 1: `uvicorn backend.main:app --port 8000`
   - Terminal 2: `streamlit run frontend/app.py`
3. `chroma_db/` exists (any previously indexed document is fine — persistence
   is itself part of the demo).
4. **Demo PDF chosen**: a small, text-based PDF (10–15 pages). The original
   transformer paper (`arxiv.org/pdf/1706.03762`) works well; the questions
   below are pre-verified against it.
5. Browser tab open at `http://localhost:8501`, sidebar shows "New session"
   (click it once for a clean slate).

---

## 0:00–0:15 — Opening

**Action:** open `http://localhost:8501`.

**Shows:** "Lumen" brand, the green badge `Groq · openai/gpt-oss-120b` (the
real configured model, read live from `/health`), the DOCUMENT panel with the
upload zone.

**Say:** "Everything runs locally — extraction, chunking and embeddings all
happen on this machine. Only the final answer generation goes to the LLM."

## 0:15–1:00 — Upload and indexing

**Action:** sidebar → *Browse files* → choose the demo PDF → click
**Process PDF**.

**Shows:** "Extracting text, chunking, embedding…" spinner, then the document
card — filename, green **Indexed** badge, the four pipeline checks (text
extracted · chunked 800/150 · embedded 384-dim · stored in ChromaDB) and the
**pages / chunks / dims** stat row.

**Say (while it processes — this is the talking-point window):**
"PyMuPDF extracts the text page by page — that's what makes citations
possible. We chunk at 800 characters with 150 characters of overlap, so an
idea that straddles a boundary survives whole inside at least one chunk.
Each chunk is embedded into a 384-dimension vector and stored in ChromaDB
together with its page numbers."

**Note:** indexing a 15-page PDF takes ~15–25 s on CPU. Larger PDFs take
longer — pick a small one.

## 1:00–1:50 — Grounded question with citations

**Action:** ask exactly:

> What is the transformer architecture and what are its main components?

**Shows:** violet question bubble → "Searching N chunks…" → the answer card,
citing pages inline as *(Page 2-3)*, *(Page 5)*; beneath it, three source
cards — e.g. `Page 1 · 0.39 cosine`, `Pages 2-3 · 0.45 cosine`,
`Page 5 · 0.41 cosine` — each with a similarity bar and the chunk snippet.

**Say:** "The model never saw this document. It answers *only* from these
four retrieved chunks — the cards show the actual nearest matches with their
cosine similarity, and the page ranges point back into the PDF. Those ranges
are correct even when a chunk crosses a page break."

## 1:50–2:30 — Missing-information refusal

**Action:** ask exactly:

> What is the recipe for chocolate cake?

**Shows:** "The document doesn't contain that information." — with **no**
source cards.

**Say:** "This is deliberate. If the best match scores below a 0.2 cosine
threshold, we don't even call the LLM — it cannot invent an answer about a
document that can't support one. Retrieval plus a relevance check plus the
grounding instructions are what keep unsupported answers rare; nothing can
eliminate them entirely, and this app is built so the failure mode is an
honest refusal, not a confident invention."

## 2:30–3:00 — Close

**Say:** "The vector store persists across restarts, the REST API is typed
with Pydantic and documented at `/docs`, and the project carries 39 automated
tests covering extraction, chunking, embeddings, store behaviour, the
pipeline and the HTTP layer. Happy to walk through any file."

---

## Fallbacks

| Symptom | Response |
|---|---|
| `502` with "rate limit reached" | "That's the rate-limit guard returning a clean failure — one moment." Wait ~10 s, retry the question once. Avoid rapid-fire questions before the demo. |
| Slow indexing | The wait is the scripted talking point — narrate the pipeline steps. |
| "Cannot reach the backend" | Restart terminal 1 (`uvicorn backend.main:app --port 8000`), reload the tab, click **New session**, re-upload. |
| Upload rejected as invalid | Only text-based PDFs are supported in v1 — scanned/image PDFs are refused by design; say so and use the prepared demo PDF. |

## What NOT to claim

- Don't say the system "completely prevents hallucinations." It *reduces*
  unsupported answers through retrieval, the relevance threshold and grounding
  instructions — the design goal is that the failure mode is an honest
  refusal, not a confident invention.
- Don't cite page numbers as the document's *printed* page numbers — the app
  cites physical PDF positions (what a viewer's page navigator shows), which
  differ from printed folios when a document has cover pages.
