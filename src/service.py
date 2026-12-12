"""The RAG pipeline in one place. Both the FastAPI app and the Streamlit UI use this."""

import os
import time
import uuid
import weakref
from functools import lru_cache
from typing import Any, Dict, List

import chromadb

from src.config import settings
from src.generator import (
    condense_question,
    generate_answer,
    get_llm,
    resolve_provider,
    stream_answer,
)
from src.ingestion import load_pdf, split_documents
from src.observability import log_query, logger
from src.reranker import CrossEncoderReranker
from src.retriever import HybridRetriever
from src.vectorstore import EmbeddingManager, VectorStoreManager


class RAGService:
    """Heavy parts (embedding model, database, LLM client) are created on first use.

    You can pass your own embedder/store/llm, which is how the tests run without
    downloading a model or calling an API.
    """

    def __init__(self, embedder=None, store=None, llm=None, reranker=None):
        self._embedder = embedder
        self._store = store
        self._llm = llm
        self._reranker = reranker
        self._retriever = None

    # ---- lazily created parts ----
    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = EmbeddingManager()
        return self._embedder

    @property
    def store(self):
        if self._store is None:
            self._store = VectorStoreManager()
        return self._store

    @property
    def retriever(self):
        if self._retriever is None:
            self._retriever = HybridRetriever(self.embedder, self.store, reranker=self._reranker)
        return self._retriever

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_llm()  # raises LLMUnavailableError if no key
        return self._llm

    # ---- documents ----
    def ingest_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Read, chunk, embed and store one PDF. Re-ingesting a file replaces it."""
        source = os.path.basename(pdf_path)
        chunks = split_documents(load_pdf(pdf_path))
        embeddings = self.embedder.embed([c.page_content for c in chunks])
        added, removed = self.store.add_chunks(chunks, embeddings, source)
        self.retriever.refresh()
        return {"file": source, "chunks_indexed": added, "replaced_existing": removed > 0}

    def list_documents(self) -> List[Dict[str, Any]]:
        return [
            {"file": name, "chunks": n}
            for name, n in sorted(self.store.list_sources().items())
        ]

    def delete_document(self, filename: str) -> int:
        removed = self.store.delete_source(filename)
        self.retriever.refresh()
        return removed

    # ---- question answering ----
    def _prepare(self, query, top_k, history):
        """Rewrite follow-ups and retrieve. Returns (query, chunks, best_similarity, llm)."""
        query = (query or "").strip()
        if not query:
            raise ValueError("Question is empty.")
        llm = self.llm  # fail early (with a clear message) if no API key is set
        if history:
            query = condense_question(query, history, llm)
        result = self.retriever.retrieve(
            query, top_k=top_k or settings.TOP_K, candidates=settings.RERANK_CANDIDATES
        )
        chunks = result["chunks"]
        if result["best_similarity"] < settings.MIN_SIMILARITY:
            chunks = []  # nothing relevant: answer "not found" without calling the LLM
        return query, chunks, result["best_similarity"], llm

    def ask(self, query: str, top_k: int = None, history=None) -> Dict[str, Any]:
        start = time.perf_counter()
        query, chunks, best, llm = self._prepare(query, top_k, history)
        retrieval_ms = _ms_since(start)
        result = generate_answer(query, chunks, llm)
        log_query(query, chunks, result, best, retrieval_ms, _ms_since(start))
        return result

    def ask_stream(self, query: str, top_k: int = None, history=None):
        """Yield the answer piece by piece; the generator returns the same dict as ask()."""
        start = time.perf_counter()
        query, chunks, best, llm = self._prepare(query, top_k, history)
        retrieval_ms = _ms_since(start)
        result = yield from stream_answer(query, chunks, llm)
        result["latency_ms"] = _ms_since(start)
        log_query(query, chunks, result, best, retrieval_ms, result["latency_ms"])
        return result

    def status(self) -> Dict[str, Any]:
        provider = resolve_provider()
        model = {"groq": settings.GROQ_MODEL, "openai": settings.OPENAI_MODEL}.get(provider)
        return {
            "status": "ok",
            "documents": len(self.store.list_sources()),
            "chunks": self.store.count(),
            "llm_configured": provider is not None,
            "llm_provider": provider,
            "llm_model": model,
        }


def _ms_since(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


@lru_cache(maxsize=1)
def load_embedder() -> EmbeddingManager:
    return EmbeddingManager()


@lru_cache(maxsize=1)
def load_reranker():
    """The reranker model, or None if it is switched off or cannot be loaded."""
    if not settings.RERANK:
        return None
    try:
        return CrossEncoderReranker()
    except Exception as exc:  # no internet, out of memory, ...
        logger.warning("Reranker disabled: %s: %s", type(exc).__name__, exc)
        return None


@lru_cache(maxsize=1)
def get_service() -> RAGService:
    """One shared, persistent service. Used by the REST API."""
    return RAGService(embedder=load_embedder(), reranker=load_reranker())


def create_session_service() -> RAGService:
    """A private, in-memory service for one browser session. Used by the Streamlit UI.

    Visitors never see each other's documents. The models are shared to save memory, and
    the collection is deleted when the session's service is garbage collected.
    """
    client = chromadb.EphemeralClient()
    name = f"session_{uuid.uuid4().hex}"
    store = VectorStoreManager(client=client, collection_name=name)
    service = RAGService(embedder=load_embedder(), store=store, reranker=load_reranker())
    weakref.finalize(service, _drop_collection, client, name)
    return service


def _drop_collection(client, name):
    try:
        client.delete_collection(name)
    except Exception:  # already gone, or the interpreter is shutting down
        pass
