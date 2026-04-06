import logging
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL, EMBEDDING_DEVICE, MODELS_DIR, EMBEDDING_QUERY_PREFIX

logger = logging.getLogger(__name__)

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        cache_dir = Path(MODELS_DIR)
        model_slug = EMBEDDING_MODEL.replace("/", "--")
        cached_path = cache_dir / f"sentence-transformers_{model_slug}"
        if cached_path.exists():
            logger.info("Loading embedding model from cache: %s", cached_path)
        else:
            logger.info("Embedding model not found locally. Downloading: %s", EMBEDDING_MODEL)
        cache_dir.mkdir(parents=True, exist_ok=True)
        _model = SentenceTransformer(EMBEDDING_MODEL, device=EMBEDDING_DEVICE, cache_folder=str(cache_dir))
        logger.info("Embedding model ready. Dimension: %d", _model.get_sentence_embedding_dimension())
    return _model


def encode_texts(texts: list[str], batch_size: int = 64, normalize: bool = True) -> np.ndarray:
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 100,
        convert_to_numpy=True,
    )
    if normalize:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        embeddings = embeddings / norms
    return embeddings.astype(np.float32)


def encode_query(query: str) -> np.ndarray:
    prefixed = (EMBEDDING_QUERY_PREFIX + query) if EMBEDDING_QUERY_PREFIX else query
    return encode_texts([prefixed])
