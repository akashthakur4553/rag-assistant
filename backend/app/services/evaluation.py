import logging

import numpy as np

from app.services.embeddings import encode_texts
from app.services.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

_PRECISION_THRESHOLD = 0.5


def compute_metrics(
    question: str,
    answer: str,
    chunks: list[RetrievedChunk],
) -> dict[str, float]:
    if not chunks:
        return {
            "context_precision": 0.0,
            "avg_retrieval_score": 0.0,
            "answer_faithfulness": 0.0,
        }

    scores = [s if not np.isnan(s) else 0.0 for s in (c.score for c in chunks)]
    context_precision = sum(1 for s in scores if s >= _PRECISION_THRESHOLD) / len(scores)
    avg_retrieval_score = float(np.mean(scores))

    faithfulness = 0.0
    if answer.strip():
        try:
            context_text = " ".join(c.text for c in chunks)
            vecs = encode_texts([answer, context_text], normalize=True)
            faithfulness = float(np.clip(np.dot(vecs[0], vecs[1]), 0.0, 1.0))
        except Exception:
            logger.warning("Could not compute answer_faithfulness.", exc_info=True)

    return {
        "context_precision": round(context_precision, 3),
        "avg_retrieval_score": round(avg_retrieval_score, 3),
        "answer_faithfulness": round(faithfulness, 3),
    }
