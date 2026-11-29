"""Lumen UI: Streamlit frontend for the PDF RAG Assistant.

Visual language carried over from the saved 'Lumen' design: near-black
background with violet/cyan glows, glassy cards, Space Grotesk / Inter /
JetBrains Mono, page-source cards with cosine bars. Behavior is unchanged:
sidebar upload -> POST /upload, chat -> POST /ask with grounded sources.

Streamlit can't reproduce the design's three-column layout literally, so the
Retrieval Inspector's content (page + cosine score per chunk) is folded into
the source cards shown under each answer.
"""

import html
import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Lumen — PDF RAG Assistant", layout="centered")

# --- design system (tokens lifted from the Lumen design) --------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

    :root{
      --bg:#07080F; --panel:rgba(17,19,38,.72); --line:rgba(139,124,255,.16);
      --violet:#8B7CFF; --cyan:#4FD1E8; --green:#5EEAB4;
      --text:#E8E9F3; --muted:#B4B7D1; --dim:#9EA1BD;
    }
    .stApp{
      background:
        radial-gradient(1100px 520px at 82% -8%, rgba(139,124,255,.13), transparent 60%),
        radial-gradient(900px 480px at -8% 108%, rgba(79,209,232,.09), transparent 62%),
        var(--bg);
      font-family:'Inter',-apple-system,BlinkMacSystemFont,sans-serif; color:var(--text);}
    h1,h2,h3,.head-title{font-family:'Space Grotesk','Inter',sans-serif;}
    .mono{font-family:'JetBrains Mono',monospace;}
    .stApp p, .stApp li{color:var(--muted);}
    .stApp h2, .stApp h3{color:var(--text);}

    /* Streamlit chrome off — the design has no top bar or footer */
    [data-testid="stHeader"]{display:none;}
    [data-testid="stMainMenu"]{display:none;}
    [data-testid="stFooter"]{display:none;}
    #MainMenu, footer{visibility:hidden;}

    /* sidebar = document panel */
    [data-testid="stSidebar"]{background:rgba(10,11,21,.92); border-right:1px solid var(--line);}
    .eyebrow{font-family:'JetBrains Mono',monospace;font-size:10.5px;letter-spacing:.18em;
      color:var(--dim);text-transform:uppercase;margin:20px 2px 8px;}

    /* drop zone */
    [data-testid="stFileUploaderDropzone"]{border:1px dashed rgba(139,124,255,.45);
      background:rgba(139,124,255,.05);border-radius:14px;}
    [data-testid="stFileUploaderDropzone"] *{color:var(--dim);font-size:12.5px;}

    /* chat */
    [data-testid="stChatMessage"]{background:var(--panel);border:1px solid var(--line);
      border-radius:14px;}
    [data-testid="stChatMessageAvatarUser"]{display:none;}
    [data-testid="stChatMessageAvatarAssistant"]{background:linear-gradient(135deg,#8B7CFF,#7B6BFF)!important;
      border-radius:9px!important;border:none!important;}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){
      background:linear-gradient(135deg,rgba(139,124,255,.38),rgba(123,107,255,.26));
      border-color:rgba(139,124,255,.5);}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) .stMarkdown p,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) .stMarkdown li{
      color:#F3F2FF;}
    [data-testid="stChatInput"] textarea{background:rgba(17,19,38,.85);
      border:1px solid rgba(139,124,255,.28);border-radius:12px;color:var(--text);}
    [data-testid="stChatInput"] button{background:var(--violet);border:none;}

    /* buttons */
    .stButton>button{border-radius:999px;border:1px solid rgba(139,124,255,.32);
      background:rgba(139,124,255,.10);color:#C9CBE0;font-size:13px;}
    .stButton>button:hover{border-color:rgba(139,124,255,.65);color:var(--text);}
    .stButton>button[kind="primary"]{background:linear-gradient(135deg,#8B7CFF,#7B6BFF);
      border:none;color:#0B0C1B;font-weight:600;}

    /* page-source cards (folded-in Retrieval Inspector) */
    .page-card{background:var(--panel);border:1px solid var(--line);border-radius:12px;
      padding:10px 12px;min-height:150px;max-height:190px;overflow:hidden;}
    .page-card .pg{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--violet);
      letter-spacing:.06em;margin-bottom:6px;}
    .page-card .score{font-family:'JetBrains Mono',monospace;font-size:10.5px;color:var(--cyan);}
    .page-card .bar{height:4px;border-radius:2px;background:rgba(139,124,255,.15);margin:4px 0 8px;}
    .page-card .bar>span{display:block;height:4px;border-radius:2px;
      background:linear-gradient(90deg,#4FD1E8,#8B7CFF);}
    .page-card .sn{font-size:11.5px;line-height:1.45;color:var(--muted);}

    /* badges */
    .badge{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;
      border:1px solid rgba(94,234,180,.35);background:rgba(94,234,180,.08);
      font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--green);white-space:nowrap;}
    .dot{width:6px;height:6px;border-radius:50%;background:var(--green);}

    /* document card in the sidebar */
    .doc-card{background:var(--panel);border:1px solid var(--line);border-radius:14px;
      padding:14px;margin-top:10px;}
    .doc-card .doc-name{font-family:'JetBrains Mono',monospace;font-size:12.5px;color:var(--text);
      word-break:break-all;}
    .pill-green{display:inline-block;padding:2px 9px;border-radius:999px;margin-top:8px;
      border:1px solid rgba(94,234,180,.4);background:rgba(94,234,180,.1);
      font-family:'JetBrains Mono',monospace;font-size:10.5px;color:var(--green);}
    .doc-card ul{list-style:none;padding:0;margin:10px 0 0;}
    .doc-card li{display:flex;align-items:center;gap:8px;font-size:12.5px;color:var(--muted);
      padding:3px 0;}
    .stat-row{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-top:10px;}
    .stat{background:var(--panel);border:1px solid var(--line);border-radius:12px;
      padding:10px 6px;text-align:center;}
    .stat .v{font-family:'JetBrains Mono',monospace;font-size:20px;color:var(--text);}
    .stat .k{font-size:10.5px;color:var(--dim);letter-spacing:.08em;text-transform:uppercase;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- session state -----------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{role, content, sources?}, ...]
if "doc_id" not in st.session_state:
    st.session_state.doc_id = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "stats" not in st.session_state:
    st.session_state.stats = None  # {"pages": int, "chunks": int}
if "model" not in st.session_state:
    st.session_state.model = None


def _backend_model() -> str:
    """Model name for the header badge, straight from /health."""
    if st.session_state.model is None:
        try:
            st.session_state.model = requests.get(
                f"{BACKEND_URL}/health", timeout=5
            ).json().get("model", "groq")
        except requests.ConnectionError:
            st.session_state.model = "backend offline"
    return st.session_state.model


def _page_label(source: dict) -> str:
    """Page label: "Page 3", or "Pages 2-3" for a chunk spanning a break."""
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


CHECK_SVG = (
    '<svg width="12" height="12" viewBox="0 0 16 16" aria-hidden="true">'
    '<path d="M3 8.5l3.2 3L13 4.5" stroke="#5EEAB4" stroke-width="2" fill="none" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

LOGO_SVG = (
    '<svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true">'
    '<rect x="1" y="1" width="24" height="24" rx="8" fill="#8B7CFF"/>'
    '<path d="M13 5.5l1.9 5.6 5.6 1.9-5.6 1.9L13 20.5l-1.9-5.6-5.6-1.9 5.6-1.9z" '
    'fill="#0B0C1B"/></svg>'
)

SUGGESTIONS = [
    "Summarize this document",
    "What are the key takeaways?",
    "What methodology is described?",
]

# --- sidebar: document panel --------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;margin:4px 0 2px;">'
        f"{LOGO_SVG}"
        f'<span class="head-title" style="font-size:22px;font-weight:700;color:var(--text);">'
        f"Lumen</span></div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="eyebrow">Document</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Drag a PDF here, or browse files", type=["pdf"])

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
                    st.session_state.stats = {
                        "pages": info["pages"],
                        "chunks": info["chunks"],
                    }
                    st.rerun()
                else:
                    st.error(f"Upload failed: {_error_detail(resp)}")
            except requests.ConnectionError:
                st.error(
                    "Cannot reach the backend. Start it with: "
                    "`uvicorn backend.main:app --port 8000`"
                )

    if st.session_state.doc_name:
        stats = st.session_state.stats or {}
        checks = (
            "<li>" + CHECK_SVG + "Text extracted</li>"
            "<li>" + CHECK_SVG + "Chunked, 800 / 150 overlap</li>"
            "<li>" + CHECK_SVG + "Embedded, 384-dim</li>"
            "<li>" + CHECK_SVG + "Stored in ChromaDB</li>"
        )
        st.markdown(
            f'<div class="doc-card"><div class="doc-name">'
            f"{html.escape(st.session_state.doc_name)}</div>"
            f'<span class="pill-green">Indexed</span><ul>{checks}</ul></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="stat-row">'
            f'<div class="stat"><div class="v">{stats.get("pages", "—")}</div>'
            '<div class="k">pages</div></div>'
            f'<div class="stat"><div class="v">{stats.get("chunks", "—")}</div>'
            '<div class="k">chunks</div></div>'
            '<div class="stat"><div class="v">384</div><div class="k">dims</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div style="margin-top:18px;">', unsafe_allow_html=True)
    if st.button("New session"):
        st.session_state.messages = []
        st.session_state.doc_id = None
        st.session_state.doc_name = None
        st.session_state.stats = None
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# --- main header ----------------------------------------------------------------
head_l, head_r = st.columns([4, 1])
with head_l:
    st.markdown(
        '<div class="head-title" style="font-size:24px;font-weight:700;">'
        "Chat with your document</div>"
        '<div style="font-size:13px;color:var(--dim);margin-top:2px;">'
        "Answers grounded in retrieved pages only</div>",
        unsafe_allow_html=True,
    )
with head_r:
    st.markdown(
        f'<div style="text-align:right;margin-top:6px;">'
        f'<span class="badge"><span class="dot"></span>Groq · '
        f"{html.escape(_backend_model())}</span></div>",
        unsafe_allow_html=True,
    )

def _render_sources(sources: list[dict]) -> None:
    """Page-source cards with cosine bars (the folded-in Retrieval Inspector)."""
    cols = st.columns(len(sources))
    for col, s in zip(cols, sources):
        sim = s.get("similarity") or 0.0
        pct = int(round(sim * 100))
        col.markdown(
            f'<div class="page-card">'
            f'<div class="pg">{_page_label(s)}</div>'
            f'<div class="score">{sim:.2f} cosine</div>'
            f'<div class="bar"><span style="width:{pct}%"></span></div>'
            f'<div class="sn">{html.escape(s["snippet"])}…</div>'
            "</div>",
            unsafe_allow_html=True,
        )


# --- chat area -------------------------------------------------------------------
if not st.session_state.messages:
    st.markdown(
        '<div style="margin-top:28px;color:var(--dim);font-size:14px;">'
        "Upload a PDF in the sidebar to get started. Answers cite the pages they came from."
        "</div>",
        unsafe_allow_html=True,
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
    if msg.get("role") == "assistant" and msg.get("sources"):
        _render_sources(msg["sources"])

# Suggestion chips
chip_cols = st.columns(3, gap="small")
chip_question = None
for col, label in zip(chip_cols, SUGGESTIONS):
    if col.button(label):
        chip_question = label

question = st.chat_input("Ask anything about your document…")
if question is None:
    question = chip_question

if question:
    with st.chat_message("user"):
        st.markdown(question)

    chunk_count = (st.session_state.stats or {}).get("chunks")
    searching = f"Searching {chunk_count} chunks…" if chunk_count else "Searching chunks…"
    with st.chat_message("assistant"):
        with st.spinner(searching):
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
                    content, sources = f"Error: {_error_detail(resp)}", []
            except requests.ConnectionError:
                content, sources = (
                    "Error: cannot reach the backend. Is FastAPI running on port 8000?",
                    [],
                )

        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append(
            {"role": "assistant", "content": content, "sources": sources}
        )
        st.markdown(content)
    if sources:
        _render_sources(sources)
