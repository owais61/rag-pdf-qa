"""Re-order retrieved chunks with a cross-encoder.

Embedding search compares the question and a chunk separately. A cross-encoder reads both
together, which is slower but more accurate, so it is only used on a few candidates.
"""

from typing import List

from src.config import settings


class CrossEncoderReranker:
    def __init__(self, model_name: str = None):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name or settings.RERANKER_MODEL)

    def score(self, query: str, texts: List[str]) -> List[float]:
        """Higher means more relevant."""
        scores = self.model.predict([(query, t) for t in texts], show_progress_bar=False)
        return [float(s) for s in scores]
