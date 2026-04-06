import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import CORS_ORIGINS, DOCUMENTS_DIR
from app.routers.ask import router

os.environ["TOKENIZERS_PARALLELISM"] = "false"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up...")

    try:
        from app.services.ingestion import load_documents
        from app.services.retriever import vector_store

        if vector_store.load():
            logger.info("Loaded cached index (%d vectors).", vector_store.size)
        else:
            logger.info("Ingesting documents from %s...", DOCUMENTS_DIR)
            chunks = load_documents(DOCUMENTS_DIR)
            if chunks:
                vector_store.build_index(chunks)
                vector_store.save()
                logger.info("Done: %d chunks indexed.", vector_store.size)
            else:
                logger.warning("No documents found in %s.", DOCUMENTS_DIR)

    except Exception:
        logger.exception("Ingestion failed. POST /ingest to retry.")

    logger.info("Server ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="RAG Knowledge Assistant",
    description="Ask questions over your documents, powered by local models.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
