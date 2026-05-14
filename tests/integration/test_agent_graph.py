from pathlib import Path
from typing import cast

from src.orchestration.graph import build_agent_graph
from src.orchestration.state import AgentState
from src.retrieval.chunking import TextChunker
from src.retrieval.embeddings import DeterministicHashEmbeddingModel
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.schemas import Document


def test_agent_graph_returns_verified_grounded_response() -> None:
    corpus_dir = Path("benchmarks/sample_corpus")

    documents = [
        Document(
            doc_id=path.stem, text=path.read_text(encoding="utf-8"), metadata={"source": str(path)}
        )
        for path in corpus_dir.rglob("*.md")
    ]

    chunks = TextChunker(chunk_size=512, overlap=32).chunk_documents(documents)

    retriever = HybridRetriever(
        embedding_model=DeterministicHashEmbeddingModel(dimensions=128),
        bm25_weight=0.7,
        dense_weight=0.3,
    )
    retriever.index(chunks)

    graph = build_agent_graph(retriever)

    result = cast(
        AgentState,
        graph.invoke({"query": "What combines BM25 and dense semantic retrieval"}),
    )

    assert result["retrieved_context"]
    assert result["final_response"]
    assert result["verified"] is True
    assert "[1]" in result["final_response"]
