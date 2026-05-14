from __future__ import annotations

import numpy as np

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.embeddings import EmbeddingModel
from src.retrieval.schemas import Chunk, RetrievalResult


class HybridRetriever:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
        rrf_k: int = 60,
    ) -> None:
        self.embedding_model = embedding_model
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.rrf_k = rrf_k

        self._bm25 = BM25Retriever()
        self._chunks: list[Chunk] = []
        self._dense_matrix: np.ndarray | None = None

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._bm25.index(chunks)
        self._dense_matrix = self.embedding_model.encode([chunk.text for chunk in chunks])

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        if self._dense_matrix is None:
            raise RuntimeError("Hybrid index has not been built.")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        candidate_k = min(len(self._chunks), max(top_k * 4, top_k))

        bm25_results = self._bm25.search(query, top_k=candidate_k)
        dense_results = self._dense_search(query, top_k=candidate_k)

        fused_scores: dict[str, float] = {}

        for rank, result in enumerate(bm25_results, start=1):
            fused_scores[result.chunk_id] = fused_scores.get(result.chunk_id, 0.0) + (
                self.bm25_weight / (self.rrf_k + rank)
            )

        for rank, result in enumerate(dense_results, start=1):
            fused_scores[result.chunk_id] = fused_scores.get(result.chunk_id, 0.0) + (
                self.dense_weight / (self.rrf_k + rank)
            )

        chunks_by_id = {chunk.chunk_id: chunk for chunk in self._chunks}

        ranked = sorted(
            fused_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]

        return [
            RetrievalResult(
                chunk_id=chunk_id,
                text=chunks_by_id[chunk_id].text,
                score=float(score),
                metadata=chunks_by_id[chunk_id].metadata,
            )
            for chunk_id, score in ranked
        ]

    def _dense_search(self, query: str, top_k: int) -> list[RetrievalResult]:
        if self._dense_matrix is None:
            raise RuntimeError("Dense index has not been built.")

        query_vector = self.embedding_model.encode([query])[0]
        scores = self._dense_matrix @ query_vector

        ranked_indices = np.argsort(scores)[::-1][:top_k]

        return [
            RetrievalResult(
                chunk_id=self._chunks[index].chunk_id,
                text=self._chunks[index].text,
                score=float(scores[index]),
                metadata=self._chunks[index].metadata,
            )
            for index in ranked_indices
        ]
