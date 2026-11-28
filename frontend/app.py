"""Streamlit frontend.

Stage 1 stub — proves the UI boots. The real interface (PDF upload, chat
history, source references) is built in Stage 5 and talks to the FastAPI
backend over HTTP.
"""

import streamlit as st

st.set_page_config(page_title="PDF RAG Assistant", page_icon="📄", layout="centered")

st.title("PDF RAG Assistant")
st.caption("Skeleton build — PDF upload and chat arrive in Stage 5.")
