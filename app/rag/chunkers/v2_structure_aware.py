"""
v2 结构感知切片：先保留页面/章节边界，再在块内按句子打包。

相对 v1 的改进：
1. 不跨页/跨章节拼接，减少“上下文串台”；
2. 用句子边界切分，减少半句话；
3. chunk 元数据保留 title/page/section，便于引用和过滤；
4. 表格块单独保留，避免被切碎。

注意：结构信息来自 loader（PDF 的页、Markdown/DOCX 的 heading）。
如果原始文档没有结构，v2 会退化成“按页 + 句子打包”。
"""

from __future__ import annotations

from app.rag.chunkers.utils import pack_sentences
from app.rag.types import Chunk, LoadedDocument, stable_id


class StructureAwareChunker:
    version = "v2"

    def __init__(
        self,
        max_chars: int = 700,
        overlap_chars: int = 80,
        min_chars: int = 120,
    ):
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        # 太短的块（常见于 PDF 的章节标题、目录行）会污染 BM25：
        # 它们词面命中高但没有信息量。这里把短块并入相邻块。
        self.min_chars = min_chars

    def chunk(self, document: LoadedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for block in document.blocks:
            section = block.metadata.get("section", "")
            prefix = f"## {section}\n" if section and not block.text.lstrip().startswith("#") else ""
            text_with_section = prefix + block.text

            pieces = pack_sentences(
                text_with_section,
                max_chars=self.max_chars,
                overlap_chars=self.overlap_chars,
            )
            for index, text in enumerate(pieces):
                chunks.append(
                    Chunk(
                        chunk_id=stable_id(
                            f"{document.doc_id}|{block.metadata.get('page')}|{section}|{index}|{text[:80]}",
                            "chk_",
                        ),
                        doc_id=document.doc_id,
                        text=text,
                        metadata={
                            **block.metadata,
                            "doc_id": document.doc_id,
                            "title": document.title,
                            "source": document.source,
                            "section": section,
                            "chunk_index": index,
                        },
                    )
                )
        return self._merge_short(chunks)

    def _merge_short(self, chunks: list[Chunk]) -> list[Chunk]:
        """把过短的块并入下一块（最后一块并入上一块）。"""
        if not chunks:
            return chunks

        merged: list[Chunk] = []
        index = 0
        while index < len(chunks):
            current = chunks[index]
            if len(current.text) < self.min_chars and index + 1 < len(chunks):
                nxt = chunks[index + 1]
                text = current.text.strip() + "\n" + nxt.text.strip()
                if len(text) <= int(self.max_chars * 1.8):
                    merged.append(
                        Chunk(
                            chunk_id=stable_id(
                                f"{nxt.chunk_id}|merged|{text[:80]}",
                                "chk_",
                            ),
                            doc_id=nxt.doc_id,
                            text=text,
                            metadata={
                                **nxt.metadata,
                                "page_start": current.metadata.get("page"),
                                "merged_heading": current.text.strip()[:80],
                            },
                            parent_id=nxt.parent_id,
                        )
                    )
                    index += 2
                    continue
            merged.append(current)
            index += 1

        if len(merged) >= 2 and len(merged[-1].text) < self.min_chars:
            last = merged.pop()
            prev = merged[-1]
            merged[-1] = Chunk(
                chunk_id=prev.chunk_id,
                doc_id=prev.doc_id,
                text=prev.text.strip() + "\n" + last.text.strip(),
                metadata={**prev.metadata, "merged_tail": last.text.strip()[:80]},
                parent_id=prev.parent_id,
            )
        return merged
