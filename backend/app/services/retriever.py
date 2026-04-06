import logging
import pickle
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from app.config import CHROMA_PATH, TOP_K, RETRIEVE_CANDIDATES
from app.services.embeddings import encode_texts, encode_query
from app.services.ingestion import TextChunk

logger = logging.getLogger(__name__)

COLLECTION_NAME = "rag_chunks"
_BM25_PICKLE = Path(CHROMA_PATH) / "bm25_index.pkl"


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float


class VectorStore:
    def __init__(self):
        self._client: chromadb.PersistentClient | None = None
        self._collection = None
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus: list[tuple[str, str]] = []

    def _get_collection(self):
        if self._client is None:
            self._client = chromadb.PersistentClient(
                path=CHROMA_PATH,
                settings=Settings(anonymized_telemetry=False),
            )
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    @property
    def size(self) -> int:
        try:
            return self._get_collection().count()
        except Exception:
            return 0

    @property
    def num_documents(self) -> int:
        try:
            col = self._get_collection()
            results = col.get(include=["metadatas"])
            sources = {m["source"] for m in results["metadatas"] if m}
            return len(sources)
        except Exception:
            return 0

    def build_index(self, chunks: list[TextChunk]) -> None:
        if not chunks:
            logger.warning("No chunks to index.")
            return

        col = self._get_collection()
        col.delete(where={"source": {"$ne": ""}})

        texts = [c.text for c in chunks]
        logger.info("Encoding %d chunks...", len(texts))
        embeddings = encode_texts(texts).tolist()

        col.upsert(
            ids=[f"{c.source}::{c.chunk_index}" for c in chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[{"source": c.source, "chunk_index": c.chunk_index} for c in chunks],
        )
        logger.info("ChromaDB index built: %d vectors.", col.count())

        tokenized = [c.text.lower().split() for c in chunks]
        self._bm25 = BM25Okapi(tokenized)
        self._bm25_corpus = [(c.text, c.source) for c in chunks]

        _BM25_PICKLE.parent.mkdir(parents=True, exist_ok=True)
        with open(_BM25_PICKLE, "wb") as f:
            pickle.dump({"bm25": self._bm25, "corpus": self._bm25_corpus}, f)
        logger.info("BM25 index built: %d documents.", len(self._bm25_corpus))

    def _vector_search(self, query: str, k: int) -> list[RetrievedChunk]:
        col = self._get_collection()
        count = col.count()
        if count == 0:
            return []
        k = min(k, count)
        query_vec = encode_query(query).tolist()
        results = col.query(
            query_embeddings=query_vec,
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append(RetrievedChunk(
                text=doc,
                source=meta["source"],
                score=1.0 - dist,
            ))
        return hits

    def _bm25_search(self, query: str, k: int) -> list[RetrievedChunk]:
        if self._bm25 is None or not self._bm25_corpus:
            return []
        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        hits = []
        for idx in top_indices:
            if scores[idx] > 0:
                text, source = self._bm25_corpus[idx]
                hits.append(RetrievedChunk(text=text, source=source, score=float(scores[idx])))
        return hits

    @staticmethod
    def _rrf_merge(
        vector_hits: list[RetrievedChunk],
        bm25_hits: list[RetrievedChunk],
        top_k: int,
        k: int = 60,
    ) -> list[RetrievedChunk]:
        rrf_scores: dict[str, float] = {}
        chunks_map: dict[str, RetrievedChunk] = {}

        for rank, chunk in enumerate(vector_hits):
            rrf_scores[chunk.text] = rrf_scores.get(chunk.text, 0.0) + 1.0 / (k + rank + 1)
            chunks_map[chunk.text] = chunk

        for rank, chunk in enumerate(bm25_hits):
            rrf_scores[chunk.text] = rrf_scores.get(chunk.text, 0.0) + 1.0 / (k + rank + 1)
            if chunk.text not in chunks_map:
                chunks_map[chunk.text] = chunk

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [chunks_map[text] for text, _ in ranked]

    def search(self, query: str, top_k: int = TOP_K) -> list[RetrievedChunk]:
        col = self._get_collection()
        if col.count() == 0:
            return []

        vector_hits = self._vector_search(query, top_k)
        bm25_hits = self._bm25_search(query, top_k)
        return self._rrf_merge(vector_hits, bm25_hits, top_k)

    def save(self) -> None:
        logger.info("ChromaDB auto-persists to %s — no manual save needed.", CHROMA_PATH)

    def load(self) -> bool:
        try:
            count = self._get_collection().count()
            if count == 0:
                return False
            logger.info("Loaded existing ChromaDB collection: %d vectors.", count)

            if _BM25_PICKLE.exists():
                try:
                    with open(_BM25_PICKLE, "rb") as f:
                        data = pickle.load(f)
                    self._bm25 = data["bm25"]
                    self._bm25_corpus = data["corpus"]
                    logger.info("BM25 index loaded: %d documents.", len(self._bm25_corpus))
                except Exception:
                    logger.warning("Could not load BM25 index — keyword search disabled until next ingest.")
            return True
        except Exception:
            logger.exception("Failed to open ChromaDB at %s", CHROMA_PATH)
            return False


vector_store = VectorStore()
