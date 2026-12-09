"""
v1 朴素切片：定长窗口 + 重叠。

优点：实现简单、chunk 大小稳定、索引快。
缺点：会在句子/表格中间切断；丢失章节结构；对跨页语义不友好。

这是 RAG 的对照组，用来证明后续结构感知切片确实有收益。
"""

from __future__ import annotations

from app.rag.chunkers.utils import fixed_windows
from app.rag.types import Chunk, LoadedDocument, stable_id


class FixedChunker:
    version = "v1"

    def __init__(self, max_chars: int = 800, overlap_chars: int = 100):
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def chunk(self, document: LoadedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for block in document.blocks:
            for index, text in enumerate(
                fixed_windows(block.text, max_chars=self.max_chars, overlap_chars=self.overlap_chars)
            ):
                chunks.append(
                    Chunk(
                        chunk_id=stable_id(
                            f"{document.doc_id}|{block.metadata.get('page')}|{index}|{text[:80]}",
                            "chk_",
                        ),
                        doc_id=document.doc_id,
                        text=text,
                        metadata={
                            **block.metadata,
                            "doc_id": document.doc_id,
                            "title": document.title,
                            "source": document.source,
                            "chunk_index": index,
                        },
                    )
                )
        return chunks
