"""切片器接口。"""

from __future__ import annotations

from typing import Protocol

from app.rag.types import Chunk, LoadedDocument


class Chunker(Protocol):
    version: str

    def chunk(self, document: LoadedDocument) -> list[Chunk]: ...
