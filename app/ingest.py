import io
import re

from pypdf import PdfReader

from .config import CHUNK_OVERLAP, CHUNK_SIZE


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # prefer to break on a sentence end or space near the boundary
            cut = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def pdf_to_chunks(data: bytes) -> tuple[list[dict], int]:
    """Chunk page by page so every chunk maps to exactly one page number."""
    reader = PdfReader(io.BytesIO(data))
    chunks: list[dict] = []
    for page_no, page in enumerate(reader.pages, start=1):
        for piece in split_text(page.extract_text() or ""):
            chunks.append({"page": page_no, "text": piece})
    return chunks, len(reader.pages)
