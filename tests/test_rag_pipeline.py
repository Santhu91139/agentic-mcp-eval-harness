import pytest

from src.rag.chunker import Document, chunk_document
from src.rag.pipeline import RAGPipeline
from src.rag.sample_corpus import SAMPLE_DOCUMENTS


def test_fixed_size_chunking_respects_overlap() -> None:
    doc = Document(
        doc_id="d1",
        title="Test",
        text="A" * 100 + " " + "B" * 100 + " " + "C" * 100,
    )
    chunks = chunk_document(doc, strategy="fixed_size", chunk_size=120, overlap=20)
    assert len(chunks) >= 3
    assert all(c.strategy == "fixed_size" for c in chunks)


def test_sentence_chunking_preserves_sentences() -> None:
    doc = SAMPLE_DOCUMENTS[0]
    chunks = chunk_document(doc, strategy="sentence", chunk_size=200)
    assert len(chunks) >= 2
    assert all(c.text.endswith(".") for c in chunks)


def test_chunk_document_validates_overlap() -> None:
    doc = Document(doc_id="d1", title="Test", text="Short text.")
    with pytest.raises(ValueError, match="overlap"):
        chunk_document(doc, chunk_size=50, overlap=50)


def test_rag_pipeline_retrieves_relevant_runbook() -> None:
    rag = RAGPipeline(collection_name="test_relevance", in_memory=True)
    rag.ingest_documents(SAMPLE_DOCUMENTS, strategy="sentence", chunk_size=240)

    hits = rag.retrieve("OAuth key rotation auth-service latency", top_k=2)
    assert len(hits) == 2
    assert hits[0].doc_id == "runbook-auth"


def test_rag_pipeline_filters_by_category() -> None:
    rag = RAGPipeline(collection_name="test_filter", in_memory=True)
    rag.ingest_documents(SAMPLE_DOCUMENTS, strategy="sentence", chunk_size=240)

    hits = rag.retrieve("chunking policy prompt", top_k=3, category="policy")
    assert len(hits) >= 1
    assert all(h.category == "policy" for h in hits)