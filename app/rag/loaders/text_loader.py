"""纯文本解析。"""

from __future__ import annotations

from pathlib import Path

from app.rag.types import Block, LoadedDocument, stable_id


def load_text(path: Path, root: Path) -> LoadedDocument:
    rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
    doc_id = stable_id(rel, "doc_")
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = [Block(text=text, metadata={"title": path.stem, "source": rel})] if text.strip() else []
    return LoadedDocument(doc_id=doc_id, title=path.stem, source=rel, blocks=blocks)
