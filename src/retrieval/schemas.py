from __future__ import annotations

from pydantic import BaseModel


class Document(BaseModel):
    doc_id: str
    text: str
    metadata: dict[str, str]


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, str]


class RetrievalResult(BaseModel):
    chunk_id: str
    text: str
    score: float
    metadata: dict[str, str]
