"""Central configuration for the PDF RAG Assistant.

Every tunable in the pipeline lives here — exactly one place to look and one
place to change when we adjust behaviour. All other modules import from this
file instead of hard-coding values.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root (the folder containing backend/ and frontend/).
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env from the project root so secrets (GROQ_API_KEY) never live in code.
load_dotenv(BASE_DIR / ".env")

# --- LLM / Groq -----------------------------------------------------------
# Verified against the live API: GET https://api.groq.com/openai/v1/models
# (docs pages can lag behind what a key can actually call — the authoritative
# list is always the API itself). If Groq renames it again, this is the only
# line that changes.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "openai/gpt-oss-120b"

# --- Embeddings -----------------------------------------------------------
# all-MiniLM-L6-v2: small, fast, 384-dimensional sentence embeddings.
# Runs locally on CPU — no API call, no cost, and the same model must be used
# for both document chunks and user questions (they must live in the same
# vector space to be comparable).
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# --- Chunking -------------------------------------------------------------
CHUNK_SIZE = 800      # characters per chunk (~1-2 paragraphs)
CHUNK_OVERLAP = 150   # characters shared between consecutive chunks, so ideas
                      # that cross a chunk boundary stay findable

# --- Retrieval ------------------------------------------------------------
TOP_K = 4             # number of chunks retrieved per question
# Below this cosine similarity, we assume the document can't answer and skip
# the LLM entirely (measured: on-topic ~0.4-0.55, off-topic ~0.09).
MIN_SIMILARITY = 0.2

# --- ChromaDB -------------------------------------------------------------
CHROMA_PERSIST_DIR = str(BASE_DIR / "chroma_db")
CHROMA_COLLECTION = "pdf_rag"

# --- Uploads --------------------------------------------------------------
MAX_UPLOAD_MB = 20    # sanity limit for uploaded PDFs
