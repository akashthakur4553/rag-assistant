import logging
import re
from collections.abc import Iterator
from pathlib import Path

from llama_cpp import Llama
from huggingface_hub import hf_hub_download

from app.config import (
    LLM_CONTEXT_LENGTH,
    LLM_MAX_TOKENS,
    LLM_MODEL_FILE,
    LLM_MODEL_REPO,
    LLM_TEMPERATURE,
    LLM_THREADS,
    LLM_TOP_P,
    MODELS_DIR,
)
from app.core.models import HistoryMessage
from app.services.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

_llm: Llama | None = None

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to a set of retrieved document passages.\n"
    "Rules:\n"
    "1. If the answer is present in the provided context, use it and cite nothing extra.\n"
    "2. If the context does not contain enough information, answer from your general "
    "knowledge but start your reply with a brief note such as: "
    "\"The provided documents don't cover this, but based on general knowledge:\"\n"
    "3. For greetings or small talk, reply in one short sentence — no elaboration.\n"
    "4. Keep answers brief: 1–3 short paragraphs or a tight bullet list.\n"
    "5. Use markdown only when it genuinely aids clarity."
)


def _get_model_path() -> str:
    model_dir = Path(MODELS_DIR)
    model_path = model_dir / LLM_MODEL_FILE

    if model_path.exists():
        logger.info("LLM model found at: %s", model_path)
        return str(model_path)

    model_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "LLM model not found locally. Downloading %s / %s (~670 MB, may take 5-15 min)...",
        LLM_MODEL_REPO, LLM_MODEL_FILE,
    )
    path = hf_hub_download(
        repo_id=LLM_MODEL_REPO,
        filename=LLM_MODEL_FILE,
        local_dir=str(model_dir),
    )
    logger.info("Model saved to: %s", path)
    return path


def get_llm() -> Llama:
    global _llm
    if _llm is None:
        model_path = _get_model_path()
        logger.info("Loading LLM into memory (this may take a moment)...")
        _llm = Llama(
            model_path=model_path,
            n_ctx=LLM_CONTEXT_LENGTH,
            n_threads=LLM_THREADS,
            verbose=False,
        )
        logger.info("LLM loaded successfully.")
    return _llm


def _build_prompt(
    question: str,
    context_chunks: list[RetrievedChunk],
    history: list[HistoryMessage] | None = None,
) -> str:
    prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"

    for msg in (history or []):
        prompt += f"<|im_start|>{msg.role}\n{msg.content}<|im_end|>\n"

    if context_chunks:
        context_block = "\n\n---\n\n".join(
            f"[Source: {chunk.source}]\n{chunk.text}" for chunk in context_chunks
        )
        user_message = f"Context:\n{context_block}\n\nQuestion: {question}"
    else:
        user_message = question

    prompt += (
        f"<|im_start|>user\n{user_message}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n"
    )
    return prompt


_STOP_TOKENS = ["<|im_end|>", "<|im_start|>"]

_ARTIFACTS = re.compile(
    r"<\|im_end\|>|<\|im_start\|>|<\|/?(?:system|user|assistant)\|>|</s>"
)


def _clean(text: str) -> str:
    text = re.sub(r"<think>[\s\S]*?</think>", "", text)
    text = re.sub(r"<think>[\s\S]*$", "", text)
    text = _ARTIFACTS.sub("", text)
    return text.strip()


def generate_answer(
    question: str,
    context_chunks: list[RetrievedChunk],
    history: list[HistoryMessage] | None = None,
) -> str:
    llm = get_llm()
    prompt = _build_prompt(question, context_chunks, history)

    result = llm(
        prompt,
        max_tokens=LLM_MAX_TOKENS,
        temperature=LLM_TEMPERATURE,
        top_p=LLM_TOP_P,
        stop=_STOP_TOKENS,
        echo=False,
    )

    return _clean(result["choices"][0]["text"])


def stream_answer(
    question: str,
    context_chunks: list[RetrievedChunk],
    history: list[HistoryMessage] | None = None,
) -> Iterator[str]:
    llm = get_llm()
    prompt = _build_prompt(question, context_chunks, history)

    stream = llm(
        prompt,
        max_tokens=LLM_MAX_TOKENS,
        temperature=LLM_TEMPERATURE,
        top_p=LLM_TOP_P,
        stop=_STOP_TOKENS,
        echo=False,
        stream=True,
    )

    for chunk in stream:
        token = chunk["choices"][0].get("text", "")
        if token:
            yield token
