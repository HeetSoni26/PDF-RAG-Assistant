"""Streamlit frontend (Stage 5).

Talks to the FastAPI backend over HTTP:
  sidebar : PDF upload -> POST /upload -> processing status + doc info
  chat    : question   -> POST /ask   -> grounded answer + expandable sources

Chat history lives in st.session_state, so messages survive Streamlit's
re-run-everything execution model. "New session" clears the conversation and
unlocks the current document.
"""

import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="PDF RAG Assistant", page_icon="📄", layout="centered")
st.title("📄 PDF RAG Assistant")
st.caption(
    "Upload a PDF, then ask questions — every answer is grounded in the "
    "document and shows the pages it came from."
)

# --- session state ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{role, content, sources?}, ...]
if "doc_id" not in st.session_state:
    st.session_state.doc_id = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None


def _page_label(source: dict) -> str:
    """"Page 3", or "Pages 2-3" when the source chunk spans a page break."""
    end = source.get("page_end")
    if end and end > source["page_number"]:
        return f"Pages {source['page_number']}–{end}"
    return f"Page {source['page_number']}"


def _error_detail(response: requests.Response) -> str:
    """Best-effort extraction of the FastAPI `detail` field."""
    try:
        return response.json().get("detail", response.text)
    except Exception:
        return response.text or "Unknown backend error."


# --- sidebar: upload + session controls ------------------------------------
with st.sidebar:
    st.header("1 · Upload a PDF")
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded is not None and st.button("Process PDF", type="primary"):
        with st.spinner("Extracting text, chunking, embedding…"):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/upload",
                    files={
                        "file": (
                            uploaded.name,
                            uploaded.getvalue(),
                            "application/pdf",
                        )
                    },
                    timeout=600,
                )
                if resp.ok:
                    info = resp.json()
                    st.session_state.doc_id = info["doc_id"]
                    st.session_state.doc_name = info["filename"]
                    st.success(
                        f"Processed ✓ — {info['pages']} pages → "
                        f"{info['chunks']} chunks indexed."
                    )
                else:
                    st.error(f"Upload failed: {_error_detail(resp)}")
            except requests.ConnectionError:
                st.error(
                    "Cannot reach the backend. Start it with: "
                    "`uvicorn backend.main:app --port 8000`"
                )

    if st.session_state.doc_name:
        st.info(f"Current document: **{st.session_state.doc_name}**")

    if st.button("🔄 New session"):
        st.session_state.messages = []
        st.session_state.doc_id = None
        st.session_state.doc_name = None
        st.rerun()

    st.divider()
    st.caption(f"Backend: `{BACKEND_URL}`")

# --- chat area ---------------------------------------------------------------
if not st.session_state.messages:
    st.info("Upload a PDF in the sidebar to get started.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander("📄 Sources used"):
                for s in msg["sources"]:
                    st.markdown(f"**{_page_label(s)}** — {s['snippet']}…")

question = st.chat_input("Ask something about the document…")
if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant passages, then generating…"):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/ask",
                    json={"question": question, "doc_id": st.session_state.doc_id},
                    timeout=120,
                )
                if resp.ok:
                    data = resp.json()
                    content, sources = data["answer"], data["sources"]
                else:
                    content, sources = f"⚠️ {_error_detail(resp)}", []
            except requests.ConnectionError:
                content, sources = (
                    "⚠️ Cannot reach the backend. Is FastAPI running on port 8000?",
                    [],
                )

        st.session_state.messages.append(
            {"role": "user", "content": question}
        )
        st.session_state.messages.append(
            {"role": "assistant", "content": content, "sources": sources}
        )
        st.write(content)
        if sources:
            with st.expander("📄 Sources used"):
                for s in sources:
                    st.markdown(f"**{_page_label(s)}** — {s['snippet']}…")
