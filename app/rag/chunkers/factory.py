"""切片器工厂：按 RAG_VERSION 或显式参数选择版本。"""

from __future__ import annotations

from app.rag.chunkers.base import Chunker
from app.rag.chunkers.v1_fixed import FixedChunker
from app.rag.chunkers.v2_structure_aware import StructureAwareChunker
from app.rag.chunkers.v3_parent_child import ParentChildChunker


def get_chunker(version: str = "v2") -> Chunker:
    version = (version or "v2").lower()
    if version == "v1":
        return FixedChunker()
    if version == "v2":
        return StructureAwareChunker()
    if version == "v3":
        return ParentChildChunker()
    raise ValueError(f"未知切片版本：{version}")
