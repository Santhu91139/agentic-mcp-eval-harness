import hashlib
import math
import re
from typing import Any

import chromadb
from pydantic import BaseModel

from src.config import get_settings
from src.rag.chunker import Chunk, ChunkStrategy, Document, chunk_document

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def compute_local_embedding(text: str, dims: int = 128) -> list[float]:
    """Generate a normalized deterministic hashed bag-of-words embedding."""
    vec = [0.0] * dims
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dims
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[bucket] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


class RetrievedChunk(BaseModel):
    """A ranked chunk returned from semantic retrieval."""

    chunk_id: str
    doc_id: str
    title: str
    category: str
    text: str
    distance: float


class RAGPipeline:
    """Chroma-backed ingestion and retrieval pipeline."""

    def __init__(
        self,
        *,
        collection_name: str | None = None,
        persist_dir: str | None = None,
        in_memory: bool = True,
    ) -> None:
        settings = get_settings()
        self.collection_name = collection_name or settings.chroma_collection_name
        if in_memory:
            self._client: Any = chromadb.EphemeralClient()
        else:
            path = persist_dir or settings.chroma_persist_dir
            self._client = chromadb.PersistentClient(path=path)

        self._collection: Any = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def ingest_documents(
        self,
        documents: list[Document],
        *,
        strategy: ChunkStrategy = "sentence",
        chunk_size: int = 240,
        overlap: int = 40,
    ) -> list[Chunk]:
        """Chunk, embed, and upsert documents into Chroma."""
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(
                chunk_document(
                    doc,
                    strategy=strategy,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
            )

        if not all_chunks:
            return []

        self._collection.upsert(
            ids=[c.chunk_id for c in all_chunks],
            documents=[c.text for c in all_chunks],
            embeddings=[compute_local_embedding(c.text) for c in all_chunks],
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "category": c.category,
                    "strategy": c.strategy,
                    "chunk_index": c.chunk_index,
                }
                for c in all_chunks
            ],
        )
        return all_chunks

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        category: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the top-k most relevant chunks for a query."""
        count = int(self._collection.count())
        if count == 0:
            return []

        n_results = min(top_k, count)
        where_filter = {"category": category} if category else None
        raw = self._collection.query(
            query_embeddings=[compute_local_embedding(query)],
            n_results=n_results,
            where=where_filter,
        )

        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, distances, strict=True):
            results.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    doc_id=str(meta["doc_id"]),
                    title=str(meta["title"]),
                    category=str(meta["category"]),
                    text=str(text),
                    distance=float(dist),
                )
            )
        return results