from pathlib import Path

from src.retrieval.chunking import TextChunker
from src.retrieval.embeddings import DeterministicHashEmbeddingModel
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.schemas import Document


def test_hybrid_retrieval_returns_relevant_result() -> None:
    corpus_dir = Path("benchmarks/sample_corpus")

    documents = [
        Document(
            doc_id=path.stem,
            text=path.read_text(encoding="utf-8"),
            metadata={"source": str(path)},
        )
        for path in corpus_dir.glob("*.md")
    ]

    chunker = TextChunker(chunk_size=512, overlap=32)
    chunks = chunker.chunk_documents(documents)

    retriever = HybridRetriever(
        embedding_model=DeterministicHashEmbeddingModel(dimensions=128),
        bm25_weight=0.7,
        dense_weight=0.3,
    )
    retriever.index(chunks)

    results = retriever.search(
        "What combines BM25 and dense semantic retrieval?",
        top_k=2,
    )

    assert results
    assert any(result.metadata["source"].endswith("retrieval.md") for result in results)
