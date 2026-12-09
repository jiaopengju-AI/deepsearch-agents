"""PDF 解析：优先 pymupdf4llm（保留 Markdown 结构），失败时回退 pymupdf 纯文本。"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

from app.rag.types import Block, LoadedDocument, stable_id


def _page_number(meta: dict) -> int | None:
    value = meta.get("page_number") or meta.get("page")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def load_pdf(path: Path, root: Path) -> LoadedDocument:
    rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
    doc_id = stable_id(rel, "doc_")
    title = path.stem
    blocks: list[Block] = []

    # 1) pymupdf4llm：把每页转成 Markdown，保留标题/列表/表格结构
    try:
        import pymupdf4llm

        with contextlib.redirect_stdout(io.StringIO()):
            pages = pymupdf4llm.to_markdown(str(path), page_chunks=True)
        for page in pages:
            text = (page.get("text") or "").strip()
            if not text:
                continue
            meta = page.get("metadata") or {}
            blocks.append(
                Block(
                    text=text,
                    metadata={
                        "page": _page_number(meta),
                        # 引用时用文件名更稳定；PDF 内嵌标题单独保留
                        "title": title,
                        "pdf_title": meta.get("title") or "",
                        "source": rel,
                    },
                )
            )
        if blocks:
            return LoadedDocument(doc_id=doc_id, title=title, source=rel, blocks=blocks)
    except Exception:
        # 某些 PDF 可能让 pymupdf4llm 失败；不要让整条索引链路中断
        blocks = []

    # 2) 回退：pymupdf 逐页纯文本
    try:
        import pymupdf

        doc = pymupdf.open(str(path))
        try:
            for index, page in enumerate(doc, start=1):
                text = page.get_text("text").strip()
                if text:
                    blocks.append(
                        Block(
                            text=text,
                            metadata={"page": index, "title": title, "source": rel},
                        )
                    )
        finally:
            doc.close()
    except Exception:
        # 3) 最后回退：pypdf
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        for index, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                blocks.append(
                    Block(
                        text=text,
                        metadata={"page": index, "title": title, "source": rel},
                    )
                )

    return LoadedDocument(doc_id=doc_id, title=title, source=rel, blocks=blocks)
