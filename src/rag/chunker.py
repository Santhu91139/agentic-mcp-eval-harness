import re
from typing import Literal

from pydantic import BaseModel

ChunkStrategy = Literal["fixed_size", "sentence"]


class Document(BaseModel):
    """Source document before chunking."""

    doc_id: str
    title: str
    text: str
    category: str = "general"


class Chunk(BaseModel):
    """A single indexed chunk derived from a Document."""

    chunk_id: str
    doc_id: str
    title: str
    category: str
    text: str
    strategy: ChunkStrategy
    chunk_index: int


def chunk_document(
    doc: Document,
    *,
    strategy: ChunkStrategy = "fixed_size",
    chunk_size: int = 240,
    overlap: int = 40,
) -> list[Chunk]:
    """Split a Document into overlapping chunks using the chosen strategy."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size.")

    cleaned = " ".join(doc.text.split())
    if not cleaned:
        return []

    raw_chunks: list[str]
    if strategy == "sentence":
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        raw_chunks = _pack_sentences(sentences, chunk_size)
    else:
        raw_chunks = _fixed_window(cleaned, chunk_size, overlap)

    return [
        Chunk(
            chunk_id=f"{doc.doc_id}:{strategy}:{idx}",
            doc_id=doc.doc_id,
            title=doc.title,
            category=doc.category,
            text=text,
            strategy=strategy,
            chunk_index=idx,
        )
        for idx, text in enumerate(raw_chunks)
    ]


def _fixed_window(text: str, chunk_size: int, overlap: int) -> list[str]:
    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(text), step):
        segment = text[start : start + chunk_size].strip()
        if segment:
            chunks.append(segment)
        if start + chunk_size >= len(text):
            break
    return chunks


def _pack_sentences(sentences: list[str], max_chars: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        addition = len(sent) + (1 if current else 0)
        if current and current_len + addition > max_chars:
            chunks.append(" ".join(current))
            current = [sent]
            current_len = len(sent)
        else:
            current.append(sent)
            current_len += addition

    if current:
        chunks.append(" ".join(current))
    return chunks