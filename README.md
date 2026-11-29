# PDF RAG Assistant

Upload a PDF, ask questions about it, and get answers grounded in the
document, with page-level source references for every answer.

This project implements the complete RAG pipeline (Retrieval-Augmented
Generation) by hand, without a RAG framework, so every component is
inspectable and explainable.

## The problem it solves

LLMs are fluent but unreliable about documents they have never seen: they
answer from memory, invent details, and cannot point to where an answer came
from. Uploading a PDF to a chat window does not fix that. This project
retrieves the relevant passages from your document first, then lets the LLM
compose an answer strictly from them, and shows the exact pages used. If the
document cannot answer a question, the app says so instead of guessing.

## Features

- **PDF upload and indexing.** Page-by-page text extraction (PyMuPDF),
  800-character chunks with 150-character overlap, indexed with page
  metadata.
- **Local embeddings.** `all-MiniLM-L6-v2` runs on your CPU; text never
  leaves the machine until the final LLM call.
- **Persistent vector store.** ChromaDB keeps the index on disk across
  restarts. Re-uploading a PDF replaces its vectors instead of duplicating
  them.
- **Grounded answers.** The LLM sees only the retrieved chunks and is
  instructed to answer exclusively from them.
- **Relevance guard.** If the best match scores below a 0.2 cosine
  similarity threshold, the app refuses to answer rather than invent.
- **Page-level citations.** Every answer carries source cards with page
  ranges and per-chunk cosine similarity.
- **REST API.** Typed FastAPI endpoints with interactive docs at `/docs`.
- **Tested.** 39 automated tests over extraction, chunking, embeddings,
  store semantics, pipeline wiring and HTTP behavior.

| Grounded answer with sources | Honest fallback |
|--------------|-----------------|
| ![Answer with sources](screenshots/03_answer_with_sources.png) | ![Guardrail answer](screenshots/02_guardrail_not_found.png) |

![Upload screen](screenshots/01_upload_screen.png)

---

## Architecture

```
User
 │  uploads PDF / asks a question
 ▼
Streamlit frontend (frontend/app.py)
 │  HTTP
 ▼
FastAPI backend (backend/main.py)
 │
 ▼
RAG pipeline (backend/rag_pipeline.py)
 │
 ├──► PyMuPDF (services/pdf_loader.py)      page-by-page text extraction
 ├──► text_chunker.py                        800-char chunks, 150-char overlap
 ├──► Sentence Transformers                  all-MiniLM-L6-v2, 384-dim vectors
 ├──► ChromaDB (services/vector_store.py)    persistent local vector store
 ├──► retrieval.py                           cosine-similarity nearest neighbours
 └──► Groq API (services/llm_service.py)     openai/gpt-oss-120b, grounded prompt
 │
 ▼
Answer + source page references
```

```mermaid
flowchart LR
    A[User] --> B[Streamlit UI]
    B -- HTTP --> C[FastAPI]
    C --> D[RAG Pipeline]
    D --> E[PyMuPDF<br/>extract]
    E --> F[Chunker<br/>800/150]
    F --> G[Embeddings<br/>MiniLM-384]
    G --> H[(ChromaDB)]
    D --> I[Retrieval<br/>top-4 cosine]
    I --> J[Groq LLM<br/>grounded prompt]
    J --> K[Answer +<br/>page sources]
    K --> B
```

### The pipeline in one question

When you ask *"What is a transformer architecture?"* the app:

1. **Embeds your question** with the same model used for the document.
2. **Retrieves** the 4 most similar chunks from ChromaDB (cosine similarity).
3. **Guards.** If the best match scores below the similarity threshold, it
   replies *"The document doesn't contain that information."* No LLM call,
   no hallucinated filler.
4. **Generates.** Otherwise it sends only those chunks and your question to
   the LLM, with a prompt that forbids answering from background knowledge.
5. **Cites.** Displays the answer with the pages each chunk came from.

## How embeddings work in this implementation

Text is converted into a point in a 384-dimensional vector space where
**distance ≈ semantic similarity**:

- `all-MiniLM-L6-v2` (Sentence Transformers) runs locally on CPU. No API
  cost, and no data leaves the machine until the final LLM call.
- Every chunk of the PDF is encoded into a normalized 384-float vector.
- The user's question is encoded with the same model. Text embedded by two
  different models lives in different vector spaces and cannot be compared.
- Normalization (`normalize_embeddings=True`) places every vector on the
  unit sphere, making cosine similarity a plain dot product and keeping
  scores comparable across documents.

Example: *"A neural network learns patterns from training data"* vs.
*"Machine learning models are trained on datasets"* score ≈ 0.55 similarity;
vs. *"I enjoy cooking pasta"* ≈ 0.09. That gap is what powers both retrieval
and the not-found guard.

## Why ChromaDB

- **Purpose-built for this job**: stores vectors, the original chunk text
  and metadata (doc id, page numbers, filename), and answers "which stored
  vectors are nearest to this query vector" with an HNSW index in cosine
  space. No manual similarity math.
- **Persistent**: `chroma_db/` on disk survives restarts; re-opening the
  app finds all previously indexed documents (verified in the test suite).
- **Local and embedded**: no server, no account, no cloud dependency.
- **Replace-on-reupload**: each document is identified by a content hash
  (`doc_id`); re-uploading the same PDF replaces its old vectors instead of
  duplicating them.

## Setup

Requires **Python 3.12** and a free [Groq API key](https://console.groq.com).

```bash
# 1. Clone and enter the project
git clone https://github.com/HeetSoni26/PDF-RAG-Assistant.git
cd PDF-RAG-Assistant

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/macOS: source venv/bin/activate)

# 3. Install dependencies (exact versions in requirements.txt)
pip install -r requirements.txt

# 4. Configure your Groq key
copy .env.example .env         # Linux/macOS: cp .env.example .env
```

Paste your key into `.env`. The file is gitignored, so the key never
reaches Git.

### Run

Two terminals, from the project root:

```bash
# Terminal 1 — backend
venv\Scripts\activate
uvicorn backend.main:app --port 8000

# Terminal 2 — frontend
venv\Scripts\activate
streamlit run frontend/app.py
```

Open [http://localhost:8501](http://localhost:8501), upload a PDF, and wait
for the green **Indexed** badge in the sidebar. Then ask questions.

> The first run downloads the embedding model (~90 MB, cached locally), and
> ingesting a PDF takes a few seconds on CPU.

## API reference

| Method | Path | Body | Returns |
|--------|------|------|---------|
| GET | `/health` | — | `{"status": "ok", "model": "<configured model>"}` |
| POST | `/upload` | multipart `file` (PDF) | `filename, doc_id, pages, chunks, success, message` |
| POST | `/ask` | `{"question": "...", "doc_id": "...?"}` | `answer, sources[{page_number, page_end, similarity, snippet}]` |

Interactive docs at `http://localhost:8000/docs` (auto-generated by FastAPI).

## Testing

```bash
venv\Scripts\activate
pytest tests/ -v
```

39 tests cover PDF extraction (corrupt / empty / password-protected /
scanned inputs), chunking math (overlap, word integrity, page attribution),
embedding sanity, store behavior (replace-on-reupload, doc isolation,
persistence), pipeline wiring (the LLM is stubbed, so tests are free and
deterministic), and the HTTP surface.

## Design notes

- **No RAG framework.** LangChain and friends hide exactly the parts worth
  understanding. Each step here is roughly 100 readable lines.
- **Honest fallback.** A similarity threshold (0.2) skips the LLM entirely
  when the document cannot answer. That is cheaper and more honest than
  hoping the prompt alone keeps it grounded.
- **Config in one place.** Chunk size, overlap, top-k, models and
  thresholds live in `backend/config.py`.

## Limitations and future work

- **No OCR.** Scanned/image-only PDFs are rejected with a clear message.
- Chunking is character-window based; heading-aware splitting would
  preserve document structure better.
- Retrieval is pure vector search; hybrid search and reranking would
  improve precision on large documents.
- `doc_id` scoping supports multiple documents. Per-user auth and cloud
  deployment are out of scope.

---
Built by [Heet Soni](https://github.com/HeetSoni26) · Python 3.12 · PyMuPDF ·
Sentence Transformers · ChromaDB · FastAPI · Streamlit · Groq
