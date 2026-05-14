from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from src.retrieval.schemas import Chunk, RetrievalResult


class BM25Retriever:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._index: BM25Okapi | None = None

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        tokenized_corpus = [self._tokenize(chunk.text) for chunk in chunks]
        self._index = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        if self._index is None:
            raise RuntimeError("BM25 index has not been built.")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        tokenized_query = self._tokenize(query)
        scores = self._index.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )[:top_k]

        return [
            RetrievalResult(
                chunk_id=self._chunks[index].chunk_id,
                text=self._chunks[index].text,
                score=float(scores[index]),
                metadata=self._chunks[index].metadata,
            )
            for index in ranked_indices
        ]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())
