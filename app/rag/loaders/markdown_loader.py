"""Markdown / 纯文本解析：按标题切 section，保留结构。"""

from __future__ import annotations

import re
from pathlib import Path

from app.rag.types import Block, LoadedDocument, stable_id

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def load_markdown(path: Path, root: Path) -> LoadedDocument:
    rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
    doc_id = stable_id(rel, "doc_")
    text = path.read_text(encoding="utf-8", errors="replace")

    blocks: list[Block] = []
    current_section = ""
    heading_level = 0
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        content = "\n".join(buffer).strip()
        if content:
            blocks.append(
                Block(
                    text=content,
                    metadata={
                        "section": current_section,
                        "heading_level": heading_level,
                        "title": path.stem,
                        "source": rel,
                    },
                )
            )
        buffer = []

    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            flush()
            heading_level = len(match.group(1))
            current_section = match.group(2).strip()
            buffer.append(line)
        else:
            buffer.append(line)
    flush()

    return LoadedDocument(doc_id=doc_id, title=path.stem, source=rel, blocks=blocks)
