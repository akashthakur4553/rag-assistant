# RAG Knowledge Assistant (Backend)

A self-contained, locally-running FastAPI backend that ingests `.txt` and `.pdf` documents, performs hybrid retrieval (Dense + Sparse), reranks the results using a local CrossEncoder, and generates streaming answers using a local quantized LLM via `llama.cpp` — doing all of this without relying on external APIs.

## Architecture

```text
┌─────────────────────────────────┐
│         FastAPI Backend         │
│                                 │
│  ┌───────────────────────────┐  │
│  │ Ingestion & Chunking      │  │
│  │ (512 tokens / 128 overlap)│  │
│  └─────────────┬─────────────┘  │
│                │                │
│  ┌─────────────▼─────────────┐  │
│  │      Hybrid Retrieval     │  │
│  │ ┌─────────┐   ┌─────────┐ │  │
│  │ │ ChromaDB│   │  BM25   │ │  │
│  │ └────┬────┘   └────┬────┘ │  │
│  │      │             │      │  │
│  │      └─────RRF─────┘      │  │
│  └─────────────┬─────────────┘  │
│                │                │
│  ┌─────────────▼─────────────┐  │      POST /ask (JSON / SSE)
│  │ CrossEncoder Reranking    │  │ ◄─── External Clients
│  │ (TinyBERT)                │  │
│  └─────────────┬─────────────┘  │
│                │                │
│  ┌─────────────▼─────────────┐  │
│  │ Generation (llama.cpp) &  │  │
│  │ On-the-fly Evaluation     │  │
│  └───────────────────────────┘  │
└─────────────────────────────────┘
```

### Flow of Operations

1. **Ingestion (`ingestion.py`)** — During startup or triggered via API, the backend recursively loads `.txt` and `.pdf` files from the documents directory. Texts are split into 512-token chunks with 128-token overlaps.
2. **Indexing (`embeddings.py` & `retriever.py`)** — We calculate embeddings utilizing `BAAI/bge-small-en-v1.5` and build two indices concurrently:
   - A ChromaDB Persistent index for dense search (`rag_chunks` collection) utilizing cosine similarity.
   - A BM25 Okapi index for inverted-index keyword matching stored as a pickle archive.
3. **Retrieval (`retriever.py`)** — The incoming user question queries both ChromaDB and BM25 independently. Results are merged via **Reciprocal Rank Fusion (RRF)** to extract 20 top candidate chunks.
4. **Reranking (`reranker.py`)** — The candidate context chunks and the query string are passed into the `cross-encoder/ms-marco-TinyBERT-L-2-v2` Cross-Encoder model. The model computes pair-wise similarity scores, applies sigmoid normalization, and the absolute top 5 contextual chunks are selected.
5. **Generation (`generator.py`)** — The assembled context chunks and user question are wrapped in a prompt template, feeding into the `Qwen3.5-2B-Q4_K_M-GGUF` model via `llama-cpp-python`. The tokens are generated iteratively and stream back securely.

### Tech Stack & Configuration Choices

| Component | Default Tool / Model | Rationale |
|-----------|----------------------|-----------|
| **Embeddings** | `BAAI/bge-small-en-v1.5` | Exceptional text clustering and embedding mapping via `sentence-transformers`. |
| **Vector Index** | ChromaDB (`hnsw:space: cosine`) + BM25Okapi | Resilient persistent dense storage mixed with sparse BM25 retrieval for optimal hybrid recall. |
| **Reranker** | `cross-encoder/ms-marco-TinyBERT-L-2-v2` | Lightweight transformer-driven CrossEncoder layer capable of robustly isolating relevant passages. |
| **Generation LLM** | `Qwen3.5-2B-Q4_K_M-GGUF` | Efficient Quantized model loaded squarely into CPU context window of 32768 tokens, offering 2 Billion parameters natively. |
| **Server / API** | FastAPI + `sse-starlette` | Clean, robust Python async web service capable of streaming Server-Sent Events cleanly. |

## Evaluation Methods

The backend runs an on-the-fly RAG metrics module (`app/services/evaluation.py`), which logs pipeline viability automatically every time an `/ask` hit occurs and generation has finished. 

The evaluation module calculates the following metrics encapsulated within the `EvalMetrics` object:

- **`context_precision`**: Scrutinizes the CrossEncoder reranker scores on the finalized 5 chunks utilized to answer the question. Any chunk possessing a normalized CrossEncoder score >= 0.5 (the `_PRECISION_THRESHOLD`) classifies as a highly relevant context. The metric returns the overall ratio for the batch.
- **`avg_retrieval_score`**: The arithmetic mean of the normalized output values of the reranker acting across the retrieved set.
- **`answer_faithfulness`**: Employs vector-space semantic inference by embedding the fully generated answer and tracking it against the combined context payload embeddings (`BAAI/bge-small-en-v1.5`). The dot-product is clamped gracefully into 0.0 - 1.0 interval bounds. Helps assess if generated strings hallucinated or "drifted" from ground truth facts found in the chunks.

## API Reference

### `POST /ask`
Synchronous question-answering yielding answering payloads and evaluation objects.
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the side effects of ibuprofen?"}'
```

### `POST /ask/stream`
Streaming Server-Sent Events version of `/ask`. Progresses iteratively token by token. Dispatches a final `done` event carrying payload data containing `sources` and `eval_metrics` properties.

### `POST /ingest`
Command endpoints to force rebuild of indices upon data changes.

### `POST /upload`
Endpoint handling standard HTTP multi-part attachments dropping newly loaded files to physical storage alongside auto-ingestion queues.

### `GET /health`
Validates readiness statuses alongside collection sizes natively.

## Running the Project

### Option 1: Full System via Docker Compose (Recommended)

The easiest way to run the entire backend pipeline and its accompanying frontend interface.

```bash
# Run from the root of the project
docker-compose up --build
```

- The **Frontend API** will be accessible at: `http://localhost:3000`
- The **FastAPI Backend Services** are at: `http://localhost:8000`
- _Note: The initial boot may take a few minutes as it downloads the HuggingFace models natively to a persistent Docker volume._

**Ingesting Documents:** You can drop `.pdf` and `.txt` files directly into `backend/data/documents/` concurrently while the server is running to easily import data via the UI or API endpoints.

### Option 2: Local Backend Development (Python Native)

To run strictly the backend ecosystem for debugging:

```bash
cd backend

# Create Virtual Environment
python -m venv .venv
source .venv/bin/activate

# Fetch Requirements
pip install -r requirements.txt

# Boot the Environment!
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
