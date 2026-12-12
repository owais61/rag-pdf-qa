"""One JSON log line per question, so slow or bad answers can be investigated."""

import json
import logging

from src.config import settings

logger = logging.getLogger("rag")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def log_query(query, chunks, result, best_similarity, retrieval_ms, total_ms):
    record = {
        "event": "query",
        "retrieval_ms": retrieval_ms,
        "total_ms": total_ms,
        "best_similarity": best_similarity,
        "chunks": [{"file": c["source"], "page": c["page"]} for c in chunks],
        "answered": result["answered"],
        "usage": result["usage"],
    }
    # Questions can contain private data, so they are only logged when you ask for it.
    if settings.LOG_QUESTIONS:
        record["query"] = query
    logger.info(json.dumps(record))
