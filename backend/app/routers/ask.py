import asyncio
import json
import logging
import math
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File
from sse_starlette.sse import EventSourceResponse

from app.config import DOCUMENTS_DIR, TOP_K, RETRIEVE_CANDIDATES
from app.core.models import AskRequest, AskResponse, EvalMetrics, HealthResponse, IngestResponse, SourceInfo
from app.services.evaluation import compute_metrics
from app.services.generator import generate_answer, stream_answer, _clean
from app.services.ingestion import load_documents
from app.services.reranker import rerank
from app.services.retriever import vector_store

logger = logging.getLogger(__name__)
router = APIRouter()


def _retrieve(question: str):
    if vector_store.size == 0:
        return []
    candidates = vector_store.search(question, top_k=RETRIEVE_CANDIDATES)
    return rerank(question, candidates, top_k=TOP_K)


def _build_sources(chunks) -> list[SourceInfo]:
    by_file: dict[str, list] = {}
    for c in chunks:
        by_file.setdefault(c.source, []).append(c)
    return sorted(
        [
            SourceInfo(
                filename=src,
                score=max(c.score for c in file_chunks),
                chunks=len(file_chunks),
                passages=[c.text for c in file_chunks],
            )
            for src, file_chunks in by_file.items()
        ],
        key=lambda s: s.score,
        reverse=True,
    )


@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    chunks = _retrieve(request.question)
    sources = _build_sources(chunks)

    loop = asyncio.get_running_loop()
    answer = await loop.run_in_executor(
        None, generate_answer, request.question, chunks, request.history
    )

    metrics_dict = compute_metrics(request.question, answer, chunks)
    return AskResponse(
        answer=answer,
        sources=sources,
        eval_metrics=EvalMetrics(**metrics_dict),
    )


@router.post("/ask/stream")
async def ask_stream(request: AskRequest):
    chunks = _retrieve(request.question)
    sources = _build_sources(chunks)
    history = request.history

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _run_stream() -> None:
        try:
            for token in stream_answer(request.question, chunks, history):
                loop.call_soon_threadsafe(queue.put_nowait, ("token", token))
            logger.info("stream_answer finished, sending done signal")
        except Exception as exc:
            logger.exception("stream_answer raised an exception")
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

    loop.run_in_executor(None, _run_stream)

    async def event_generator():
        accumulated_tokens: list[str] = []
        try:
            while True:
                event_type, data = await queue.get()

                if event_type == "token":
                    accumulated_tokens.append(data)
                    yield {
                        "event": "token",
                        "data": json.dumps({"token": data}),
                    }

                elif event_type == "error":
                    logger.exception("Streaming generation failed")
                    yield {
                        "event": "error",
                        "data": json.dumps({"error": data}),
                    }
                    break

                else:
                    raw_answer = "".join(accumulated_tokens)
                    logger.info("SSE done: answer_len=%d sources=%d", len(raw_answer), len(sources))
                    try:
                        clean_answer = _clean(raw_answer)
                        metrics_dict = compute_metrics(request.question, clean_answer, chunks)
                        logger.info("metrics computed: %s", metrics_dict)
                    except Exception:
                        logger.warning("Post-stream metrics failed; sending empty metrics.", exc_info=True)
                        metrics_dict = {
                            "context_precision": 0.0,
                            "avg_retrieval_score": 0.0,
                            "answer_faithfulness": 0.0,
                        }

                    def _safe(v):
                        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                            return 0.0
                        return v

                    safe_sources = []
                    for s in sources:
                        d = s.model_dump()
                        d["score"] = _safe(d["score"])
                        safe_sources.append(d)

                    safe_metrics = {k: _safe(v) for k, v in metrics_dict.items()}

                    payload = {"sources": safe_sources, "eval_metrics": safe_metrics}
                    logger.info("Yielding done event: %s", json.dumps(payload)[:200])
                    yield {
                        "event": "done",
                        "data": json.dumps(payload),
                    }
                    break
        except asyncio.CancelledError:
            pass

    return EventSourceResponse(event_generator())


@router.post("/ingest", response_model=IngestResponse)
async def ingest():
    logger.info("Starting document ingestion from %s", DOCUMENTS_DIR)
    chunks = load_documents(DOCUMENTS_DIR)

    if not chunks:
        return IngestResponse(
            status="warning",
            documents_processed=0,
            chunks_created=0,
        )

    vector_store.build_index(chunks)
    vector_store.save()

    return IngestResponse(
        status="ok",
        documents_processed=vector_store.num_documents,
        chunks_created=vector_store.size,
    )


@router.post("/upload", response_model=IngestResponse)
async def upload_documents(files: list[UploadFile] = File(...)):
    allowed = {".pdf", ".txt"}
    docs_dir = Path(DOCUMENTS_DIR)
    docs_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for file in files:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Only PDF and TXT are allowed.",
            )
        dest = docs_dir / file.filename
        content = await file.read()
        dest.write_bytes(content)
        saved.append(file.filename)
        logger.info("Saved uploaded file: %s", dest)

    if not saved:
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    chunks = load_documents(DOCUMENTS_DIR)
    if not chunks:
        return IngestResponse(status="warning", documents_processed=0, chunks_created=0)

    vector_store.build_index(chunks)
    vector_store.save()

    return IngestResponse(
        status="ok",
        documents_processed=vector_store.num_documents,
        chunks_created=vector_store.size,
    )


@router.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        documents_loaded=vector_store.num_documents,
        index_size=vector_store.size,
    )
