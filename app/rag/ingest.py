"""
构建本地 RAG 索引。

用法：
    uv run python -m app.rag.ingest --source docs/knowledge_base --version v2
    uv run python -m app.rag.ingest --source docs/knowledge_base --version v1
    uv run python -m app.rag.ingest --source docs/knowledge_base --embedding hash

流程：
遍历文件 -> loader 解析（保留页/章节） -> chunker 切片 -> BM25 + 向量索引 -> 落盘。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import PROJECT_ROOT, get_settings
from app.rag.chunkers.factory import get_chunker
from app.rag.embedders.factory import get_embedder
from app.rag.index.manager import build_index
from app.rag.loaders.registry import iter_supported_files, load_document
from app.rag.types import Chunk


def ingest(
    source: Path,
    index_dir: Path,
    *,
    version: str = "v2",
    embedding: str = "auto",
    limit: int | None = None,
) -> dict:
    if not source.exists():
        raise FileNotFoundError(f"语料目录不存在：{source}")

    files = list(iter_supported_files(source))
    if limit:
        files = files[:limit]
    if not files:
        raise ValueError(f"在 {source} 下没有找到支持的文档（pdf/docx/md/txt）")

    print(f"发现 {len(files)} 个文档，切片版本={version}，embedding={embedding}")
    chunker = get_chunker(version)
    all_chunks: list[Chunk] = []
    doc_stats: list[dict] = []

    for path in files:
        try:
            document = load_document(path, source)
        except Exception as exc:  # noqa: BLE001
            print(f"  [跳过] {path.name}: {exc}")
            continue
        chunks = chunker.chunk(document)
        all_chunks.extend(chunks)
        doc_stats.append(
            {
                "source": document.source,
                "title": document.title,
                "blocks": len(document.blocks),
                "chunks": len(chunks),
            }
        )
        print(f"  {document.source}: blocks={len(document.blocks)}, chunks={len(chunks)}")

    if not all_chunks:
        raise ValueError("没有生成任何 chunk，请检查文档解析")

    embedder = get_embedder(embedding)
    print(f"构建索引：{len(all_chunks)} chunks，embedder={embedder.name} ...")
    index = build_index(
        all_chunks,
        embedder,
        index_dir,
        version=version,
        chunker=chunker.version,
    )

    # 文档统计，方便报告里写“语料规模”
    (index_dir / "documents.json").write_text(
        json.dumps(doc_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"完成：index={index_dir}，chunks={len(all_chunks)}，"
        f"dim={index.vector.dim}，embedder={index.meta['embedder']}"
    )
    return index.meta


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=settings.rag_corpus_dir)
    parser.add_argument("--index", type=Path, default=settings.rag_index_dir)
    parser.add_argument("--version", choices=["v1", "v2", "v3"], default=settings.rag_version)
    parser.add_argument("--embedding", choices=["auto", "local", "zhipu", "hash"], default=settings.embedding_backend)
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个文档，便于调试")
    args = parser.parse_args()

    source = args.source if args.source.is_absolute() else PROJECT_ROOT / args.source
    index_dir = args.index if args.index.is_absolute() else PROJECT_ROOT / args.index
    ingest(source, index_dir, version=args.version, embedding=args.embedding, limit=args.limit)


if __name__ == "__main__":
    sys.exit(main())
