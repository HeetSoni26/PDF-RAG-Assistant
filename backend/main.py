"""FastAPI entry point.

Three endpoints:
  GET  /health  liveness probe
  POST /upload  multipart PDF -> ingest (extract, chunk, embed, store)
  POST /ask     JSON question -> retrieval + LLM -> answer with sources

Domain errors (bad PDF, scanned PDF, missing Groq key, LLM failures) are
mapped to explicit HTTP status codes here: the pipeline raises, the API
translates, and the frontend only reads `detail`.
"""

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend import config, rag_pipeline
from backend.schemas import QueryRequest, QueryResponse, SourceRef, UploadResponse
from backend.services import llm_service
from backend.services.pdf_loader import EmptyPDFError, InvalidPDFError

app = FastAPI(title="PDF RAG Assistant", version="0.1.0")

# The Streamlit dev server may call us from either loopback spelling.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    """Liveness probe; also reports the configured model for the UI badge."""
    return {"status": "ok", "model": config.GROQ_MODEL}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile) -> UploadResponse:
    """Ingest a PDF: extract, chunk, embed, store. Returns counts + doc id."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {config.MAX_UPLOAD_MB} MB limit.",
        )
    try:
        result = rag_pipeline.ingest_pdf(data, filename=file.filename)
    except (InvalidPDFError, EmptyPDFError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return UploadResponse(**result)


@app.post("/ask", response_model=QueryResponse)
async def ask_endpoint(req: QueryRequest) -> QueryResponse:
    """Answer a question from the stored document(s)."""
    try:
        result = rag_pipeline.ask(req.question, doc_id=req.doc_id)
    except llm_service.LLMNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except llm_service.LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return QueryResponse(
        answer=result["answer"],
        sources=[SourceRef(**s) for s in result["sources"]],
    )
