"""
v3 父子切片（parent-child）。

思路：
- 用较小的 child chunk 做检索（语义集中，命中率高）；
- 命中后取它所属的 parent chunk 交给模型（上下文完整，避免“只见树木”）。

实现上：
- parent 用结构感知切片，max_chars 约 1200；
- 每个 parent 再切成 child，max_chars 约 350；
- child.metadata["parent_text"] 保存父块文本；检索只返回 child，
  pipeline 组装上下文时优先使用 parent_text。

这是 RAG v3 的一部分；v3 还会加入 query rewrite / LLM rerank / citation verify。
"""

from __future__ import annotations

from app.rag.chunkers.utils import pack_sentences
from app.rag.chunkers.v2_structure_aware import StructureAwareChunker
from app.rag.types import Chunk, LoadedDocument, stable_id


class ParentChildChunker:
    version = "v3"

    def __init__(
        self,
        parent_max_chars: int = 1200,
        child_max_chars: int = 350,
        child_overlap: int = 50,
    ):
        self.parent_max_chars = parent_max_chars
        self.child_max_chars = child_max_chars
        self.child_overlap = child_overlap
        self._parent_chunker = StructureAwareChunker(
            max_chars=parent_max_chars,
            overlap_chars=80,
        )

    def chunk(self, document: LoadedDocument) -> list[Chunk]:
        parents = self._parent_chunker.chunk(document)
        children: list[Chunk] = []
        for parent in parents:
            parent_id = stable_id(parent.chunk_id, "par_")
            # 只把 child 放进索引：parent 文本保存在 child.metadata["parent_text"]，
            # 检索命中 child 后再展开；否则 parent 会参与 BM25/向量打分，污染召回。
            for index, text in enumerate(
                pack_sentences(
                    parent.text,
                    max_chars=self.child_max_chars,
                    overlap_chars=self.child_overlap,
                )
            ):
                children.append(
                    Chunk(
                        chunk_id=stable_id(f"{parent.chunk_id}|child|{index}|{text[:80]}", "chk_"),
                        doc_id=parent.doc_id,
                        text=text,
                        metadata={
                            **parent.metadata,
                            "is_parent": False,
                            "parent_id": parent_id,
                            "parent_text": parent.text,
                            "child_index": index,
                        },
                        parent_id=parent_id,
                    )
                )
        return children
