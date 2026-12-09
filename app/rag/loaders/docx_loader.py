"""Word 解析：按标题层级保留 section，表格转成 Markdown 表格文本。"""

from __future__ import annotations

from pathlib import Path

from app.rag.types import Block, LoadedDocument, stable_id


def load_docx(path: Path, root: Path) -> LoadedDocument:
    import docx

    rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
    doc_id = stable_id(rel, "doc_")
    document = docx.Document(str(path))

    blocks: list[Block] = []
    current_section = ""
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        text = "\n".join(buffer).strip()
        if text:
            blocks.append(
                Block(
                    text=text,
                    metadata={"section": current_section, "title": path.stem, "source": rel},
                )
            )
        buffer = []

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower()
        if style.startswith("heading"):
            flush()
            current_section = text
            buffer.append(f"# {text}")
        else:
            buffer.append(text)
    flush()

    for table in document.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            rows.append("| " + " | ".join(cells) + " |")
        if rows:
            blocks.append(
                Block(
                    text="\n".join(rows),
                    metadata={
                        "section": current_section,
                        "title": path.stem,
                        "source": rel,
                        "content_type": "table",
                    },
                )
            )

    return LoadedDocument(doc_id=doc_id, title=path.stem, source=rel, blocks=blocks)
