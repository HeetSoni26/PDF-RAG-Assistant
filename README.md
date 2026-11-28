# PDF RAG Assistant

AI-powered document question-answering: upload a PDF, ask questions about it,
and get answers grounded in the document — with page-level source references.

> 🚧 Under active development. The full README (architecture, how embeddings
> work, vector DB details, setup guide, screenshots) lands at submission.

## Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.12 |
| PDF extraction | PyMuPDF |
| Embeddings | Sentence Transformers — `all-MiniLM-L6-v2` (local, 384-dim) |
| Vector database | ChromaDB (persistent, local) |
| Backend API | FastAPI |
| Frontend | Streamlit |
| Answer generation | Groq (`llama-3.3-70b-versatile`) |

## Development status

- [x] **Stage 1** — Project skeleton, central config, API schemas, dev environment
- [x] **Stage 2** — PDF text extraction + chunking
- [x] **Stage 3** — Embeddings + ChromaDB vector store
- [ ] **Stage 4** — RAG pipeline + LLM answer generation
- [ ] **Stage 5** — FastAPI endpoints + Streamlit interface
- [ ] **Stage 6** — Docs, screenshots, release
