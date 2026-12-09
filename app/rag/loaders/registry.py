"""按扩展名分发文档解析。"""

from __future__ import annotations

from pathlib import Path

from app.rag.loaders.docx_loader import load_docx
from app.rag.loaders.markdown_loader import load_markdown
from app.rag.loaders.pdf_loader import load_pdf
from app.rag.loaders.text_loader import load_text
from app.rag.types import LoadedDocument

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".txt"}


def load_document(path: str | Path, root: str | Path) -> LoadedDocument:
    path = Path(path)
    root = Path(root)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path, root)
    if ext == ".docx":
        return load_docx(path, root)
    if ext in {".md", ".markdown"}:
        return load_markdown(path, root)
    if ext == ".txt":
        return load_text(path, root)
    raise ValueError(f"不支持的文件类型：{ext}")


def iter_supported_files(root: str | Path):
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path
