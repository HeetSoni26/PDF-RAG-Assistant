"""FastAPI entry point.

Stage 1: only a /health endpoint to prove the server boots.
The real endpoints (POST /upload, POST /ask) arrive in Stage 5.
"""

from fastapi import FastAPI

app = FastAPI(title="PDF RAG Assistant", version="0.1.0")


@app.get("/health")
def health() -> dict:
    """Liveness probe — also our first automated check that the app runs."""
    return {"status": "ok"}
