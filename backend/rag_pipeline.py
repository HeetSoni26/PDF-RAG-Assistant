"""RAG pipeline orchestrator.

Stage 1 stub. Implemented in Stage 4:
  - ingest_pdf(file):  pdf_loader -> chunker -> embeddings -> vector_store
  - ask(question):     embed question -> retrieve top-k -> build context ->
                       LLM answer + source references
"""
