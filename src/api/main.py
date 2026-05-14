from __future__ import annotations

from pathlib import Path
from typing import cast

from fastapi import FastAPI
from pydantic import BaseModel

from src.orchestration.graph import build_agent_graph
from src.orchestration.state import AgentState
from src.retrieval.chunking import TextChunker
from src.retrieval.embeddings import DeterministicHashEmbeddingModel
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.schemas import Document, RetrievalResult


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    response: str
    verified: bool
    evidence: list[RetrievalResult]


def build_default_retriever() -> HybridRetriever:
    corpus_path = Path("benchmarks/sample_corpus")
    documents = [
        Document(
            doc_id=path.stem,
            text=path.read_text(encoding="utf-8"),
            metadata={"source": str(path)},
        )
        for path in corpus_path.glob("*.md")
    ]

    chunks = TextChunker(chunk_size=512, overlap=32).chunk_documents(documents)

    retriever = HybridRetriever(
        embedding_model=DeterministicHashEmbeddingModel(),
        bm25_weight=0.7,
        dense_weight=0.3,
    )

    retriever.index(chunks)
    return retriever


app = FastAPI(
    title="Evaluation-Driven Agentic RAG",
    description="Offline Multi-Agent RAG System with retrieval, generation, and verification",
    version="0.1.0",
)

_retriever = build_default_retriever()
_graph = build_agent_graph(_retriever)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query")
def query(query: QueryRequest) -> QueryResponse:
    result = cast(
        AgentState,
        _graph.invoke(
            {
                "query": query.query,
            }
        ),
    )

    return QueryResponse(
        response=result["final_response"],
        verified=result["verified"],
        evidence=result.get("retrieved_context", []),
    )
