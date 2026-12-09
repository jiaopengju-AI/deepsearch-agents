"""RAG 基础数据结构。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


def stable_id(value: str, prefix: str = "") -> str:
    """根据内容生成稳定 ID，保证重建索引后引用不漂移。"""
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}{digest}" if prefix else digest


@dataclass
class Block:
    """文档中的一个结构块（一页、一个标题段落、一个表格等）。"""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedDocument:
    """解析后的文档。blocks 保留页码/章节等结构信息。"""

    doc_id: str
    title: str
    source: str
    blocks: list[Block] = field(default_factory=list)


@dataclass
class Chunk:
    """切片。metadata 里至少包含 doc_id/title/source/page/section。"""

    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    parent_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "metadata": self.metadata,
            "parent_id": self.parent_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=data["chunk_id"],
            doc_id=data["doc_id"],
            text=data["text"],
            metadata=data.get("metadata", {}),
            parent_id=data.get("parent_id"),
        )


@dataclass
class RetrievalHit:
    """一次召回结果。citation_id 在组装上下文时分配（S1、S2...）。"""

    chunk: Chunk
    score: float
    retriever: str
    citation_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        meta = self.chunk.metadata
        return {
            "citation_id": self.citation_id,
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "title": meta.get("title", ""),
            "source": meta.get("source", ""),
            "page": meta.get("page"),
            "section": meta.get("section", ""),
            "score": round(float(self.score), 6),
            "retriever": self.retriever,
            "text": self.chunk.text,
        }
