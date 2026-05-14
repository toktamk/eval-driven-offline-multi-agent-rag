from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

from src.retrieval.schemas import Chunk, Document


class TextChunker:
    def __init__(self, chunk_size: int = 512, overlap: int = 64) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0:
            raise ValueError("overlap must be non-negative")
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_documents(self, documents: Iterable[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []

        for document in documents:
            for index, text in enumerate(self._split_text(document.text)):
                chunk_id = self._make_chunk_id(document.doc_id, index, text)
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=document.doc_id,
                        text=text,
                        metadata={
                            **document.metadata,
                            "chunk_index": str(index),
                        },
                    )
                )

        return chunks

    def _split_text(self, text: str) -> list[str]:
        cleaned = self._normalize_text(text)

        if not cleaned:
            return []

        paragraphs = re.split(r"\n\s*\n", cleaned)
        chunks: list[str] = []
        current = ""

        for paragraph in paragraphs:
            paragraph = paragraph.strip()

            if not paragraph:
                continue

            if len(paragraph) > self.chunk_size:
                if current:
                    chunks.append(current.strip())
                    current = ""
                chunks.extend(self._split_long_text(paragraph))
                continue

            candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                chunks.append(current.strip())
                current = paragraph

        if current:
            chunks.append(current.strip())

        return self._apply_overlap(chunks)

    def _split_long_text(self, text: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks: list[str] = []
        current = ""

        for sentence in sentences:
            candidate = f"{current} {sentence}".strip() if current else sentence

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())

                if len(sentence) > self.chunk_size:
                    chunks.extend(self._fixed_windows(sentence))
                    current = ""
                else:
                    current = sentence

        if current:
            chunks.append(current.strip())

        return chunks

    def _fixed_windows(self, text: str) -> list[str]:
        step = self.chunk_size - self.overlap
        return [
            text[start : start + self.chunk_size].strip()
            for start in range(0, len(text), step)
            if text[start : start + self.chunk_size].strip()
        ]

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        if self.overlap == 0 or len(chunks) <= 1:
            return chunks

        overlapped = [chunks[0]]

        for previous, current in zip(chunks, chunks[1:], strict=False):
            prefix = previous[-self.overlap :].strip()
            merged = f"{prefix}\n\n{current}".strip()
            overlapped.append(merged[: self.chunk_size])

        return overlapped

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"[ \t]+", " ", text).strip()

    @staticmethod
    def _make_chunk_id(doc_id: str, index: int, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return f"{doc_id}::chunk-{index}::{digest}"
