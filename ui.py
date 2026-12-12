"""Streamlit chat UI.  Run:  streamlit run ui.py"""

import os
import tempfile

import streamlit as st

from src.config import settings
from src.generator import LLMCallError, LLMUnavailableError
from src.service import create_session_service
from src.utils import safe_filename

SAMPLE_PDF = os.path.join("docs", "sample", "technova_faq_sample.pdf")

st.set_page_config(page_title="RAG PDF Q&A", page_icon="📄")
# Each browser session gets its own private, in-memory document store.
if "service" not in st.session_state:
    with st.spinner("Loading models (the first start takes a minute)..."):
        st.session_state.service = create_session_service()
svc = st.session_state.service


def index_pdf(filename: str, data: bytes):
    """Validate, save and index an uploaded PDF. Shows the result in the sidebar."""
    try:
        name = safe_filename(filename)
    except ValueError as exc:
        st.error(str(exc))
        return
    if len(data) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File is larger than {settings.MAX_UPLOAD_MB:g} MB.")
        return
    if not data.startswith(b"%PDF-"):
        st.error("This file is not a valid PDF.")
        return

    # The PDF is only needed while it is indexed, so it is never kept on the server.
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, name)
        with open(path, "wb") as f:
            f.write(data)
        try:
            with st.spinner("Reading and indexing the PDF..."):
                result = svc.ingest_pdf(path)
            st.success(f"Indexed {result['file']} ({result['chunks_indexed']} chunks)")
        except ValueError as exc:
            st.error(str(exc))


def show_sources(sources, usage, latency_ms=None):
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for s in sources:
                st.markdown(f"**[{s['ref']}] {s['file']}, page {s['page']}**")
                st.caption(s["snippet"] + "...")
    if usage and usage.get("input_tokens") is not None:
        timing = f" · {latency_ms / 1000:.1f}s" if latency_ms is not None else ""
        st.caption(
            f"Tokens used: {usage['input_tokens']} in / {usage['output_tokens']} out{timing}"
        )


# ---------------- sidebar: documents ----------------
with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded is not None and st.button("Index PDF", type="primary"):
        index_pdf(uploaded.name, uploaded.getvalue())

    if os.path.exists(SAMPLE_PDF) and st.button("Load sample PDF"):
        with open(SAMPLE_PDF, "rb") as f:
            index_pdf(os.path.basename(SAMPLE_PDF), f.read())

    st.divider()
    documents = svc.list_documents()
    if not documents:
        st.caption("No documents yet.")
    for doc in documents:
        left, right = st.columns([4, 1])
        left.write(f"{doc['file']}  \n{doc['chunks']} chunks")
        if right.button("✕", key=f"delete_{doc['file']}", help="Remove this document"):
            svc.delete_document(doc["file"])
            st.rerun()

    st.divider()
    top_k = st.slider("Chunks to retrieve (top_k)", 1, 10, settings.TOP_K)
    status = svc.status()
    if status["llm_configured"]:
        st.caption(f"LLM: {status['llm_provider']} / {status['llm_model']}")
    else:
        st.warning(
            "No API key found. Add GROQ_API_KEY or OPENAI_API_KEY to .env "
            "(or to the app's Secrets on Streamlit Cloud) and restart."
        )
    st.caption("Your documents are private to this browser tab and are lost on reload.")

# ---------------- main: chat ----------------
st.title("📄 Ask your PDFs")
st.caption("Answers come only from your uploaded documents, with sources.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(
                message.get("sources"), message.get("usage"), message.get("latency_ms")
            )

def answer(question, history):
    """Write the reply into the current chat bubble, streaming it, and return it."""
    if not documents:
        text = "Please upload a PDF first (sidebar)."
    elif st.session_state.asked >= settings.MAX_QUESTIONS_PER_SESSION:
        text = "Question limit for this session reached."
    else:
        st.session_state.asked += 1
        reply = {}

        def pieces():
            reply.update((yield from svc.ask_stream(question, top_k=top_k, history=history)))

        try:
            with st.spinner("Thinking..."):
                st.write_stream(pieces())
            return reply
        except LLMUnavailableError as exc:
            text = f"⚠️ {exc}"
        except LLMCallError as exc:
            text = f"⚠️ The LLM request failed: {exc}"
    st.markdown(text)
    return {"answer": text, "sources": [], "usage": None}


st.session_state.setdefault("asked", 0)
question = st.chat_input("Ask a question about your documents", max_chars=1000)
if question:
    history = [
        {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        reply = answer(question, history)
        show_sources(reply["sources"], reply["usage"], reply.get("latency_ms"))

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply["answer"],
            "sources": reply["sources"],
            "usage": reply["usage"],
            "latency_ms": reply.get("latency_ms"),
        }
    )
