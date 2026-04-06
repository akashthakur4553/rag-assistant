import logging
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

from app.config import RERANK_MODEL, MODELS_DIR
from app.services.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        cache_dir = str(Path(MODELS_DIR))
        logger.info("Loading cross-encoder reranker: %s", RERANK_MODEL)
        _reranker = CrossEncoder(
            RERANK_MODEL,
            max_length=512,
            device="cpu",
        )
        logger.info("Reranker ready.")
    return _reranker


def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    if not chunks:
        return []

    reranker = get_reranker()
    pairs = [(query, chunk.text) for chunk in chunks]
    raw_scores: np.ndarray = reranker.predict(pairs)

    raw_scores = np.nan_to_num(raw_scores, nan=0.0, posinf=1e6, neginf=-1e6)

    normalised = 1.0 / (1.0 + np.exp(-raw_scores))
    normalised = np.nan_to_num(normalised, nan=0.0, posinf=1.0, neginf=0.0)

    ranked = sorted(
        zip(normalised, chunks),
        key=lambda x: x[0],
        reverse=True,
    )

    return [
        RetrievedChunk(text=chunk.text, source=chunk.source, score=chunk.score)
        for _, chunk in ranked[:top_k]
    ]
