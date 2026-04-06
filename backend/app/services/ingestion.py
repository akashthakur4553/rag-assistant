import logging
import re
from dataclasses import dataclass
from pathlib import Path

from app.config import CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    text: str
    source: str
    chunk_index: int


def extract_text_from_txt(filepath: Path) -> str:
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return filepath.read_text(encoding=encoding)
        except (UnicodeDecodeError, ValueError):
            continue
    logger.warning("Could not decode %s with any known encoding, skipping.", filepath.name)
    return ""


def extract_text_from_pdf(filepath: Path) -> str:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is required for PDF ingestion. Install it: pip install PyMuPDF"
        ) from exc

    pages = []
    with fitz.open(str(filepath)) as doc:
        for page in doc:
            page_text = page.get_text("text")
            if page_text.strip():
                pages.append(page_text)
    return "\n\n".join(pages)


SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_on_separator(text: str, separator: str) -> list[str]:
    if separator == "":
        return list(text)
    return text.split(separator)


def _recursive_split(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    for sep in SEPARATORS:
        parts = _split_on_separator(text, sep)
        if len(parts) == 1:
            continue

        chunks = []
        current = ""

        for part in parts:
            candidate = (current + sep + part) if current else part
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(part) > max_chars:
                    chunks.extend(_recursive_split(part, max_chars, overlap_chars))
                    current = ""
                else:
                    current = part

        if current:
            chunks.append(current)

        if overlap_chars > 0 and len(chunks) > 1:
            overlapped = [chunks[0]]
            for i in range(1, len(chunks)):
                prev_tail = chunks[i - 1][-overlap_chars:]
                overlapped.append(prev_tail + chunks[i])
            chunks = overlapped

        return chunks

    return [text[i : i + max_chars] for i in range(0, len(text), max_chars - overlap_chars)]


def chunk_text(text: str, chunk_size: int = 512, chunk_overlap: int = 50) -> list[str]:
    max_chars = chunk_size * 4
    overlap_chars = chunk_overlap * 4

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()

    if not text:
        return []

    raw_chunks = _recursive_split(text, max_chars, overlap_chars)
    return [c.strip() for c in raw_chunks if len(c.strip()) > 40]


def load_documents(directory: str) -> list[TextChunk]:
    doc_dir = Path(directory)
    if not doc_dir.exists():
        logger.warning("Documents directory %s does not exist.", directory)
        return []

    extractors = {
        ".txt": extract_text_from_txt,
        ".pdf": extract_text_from_pdf,
    }

    all_chunks: list[TextChunk] = []
    files = sorted(doc_dir.iterdir())

    for filepath in files:
        suffix = filepath.suffix.lower()
        if suffix not in extractors:
            continue

        logger.info("Processing %s", filepath.name)
        try:
            raw_text = extractors[suffix](filepath)
        except Exception:
            logger.exception("Failed to extract text from %s", filepath.name)
            continue

        if not raw_text.strip():
            logger.warning("No text extracted from %s, skipping.", filepath.name)
            continue

        pieces = chunk_text(raw_text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        for idx, piece in enumerate(pieces):
            all_chunks.append(TextChunk(text=piece, source=filepath.name, chunk_index=idx))

        logger.info("  → %d chunks from %s", len(pieces), filepath.name)

    logger.info("Total: %d chunks from %d files.", len(all_chunks), len(files))
    return all_chunks
