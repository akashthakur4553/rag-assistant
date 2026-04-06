from typing import Literal

from pydantic import BaseModel, Field


class EvalMetrics(BaseModel):
    context_precision: float
    avg_retrieval_score: float
    answer_faithfulness: float


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to answer based on ingested documents.",
        examples=["What are the side effects of ibuprofen?"],
    )
    history: list[HistoryMessage] = Field(
        default_factory=list,
        description="Previous conversation turns (oldest first, capped by the client).",
    )


class SourceInfo(BaseModel):
    filename: str
    score: float
    chunks: int
    passages: list[str]


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]
    eval_metrics: EvalMetrics | None = None


class IngestResponse(BaseModel):
    status: str
    documents_processed: int
    chunks_created: int


class HealthResponse(BaseModel):
    status: str
    documents_loaded: int
    index_size: int
