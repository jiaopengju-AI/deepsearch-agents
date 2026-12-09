"""
BM25 稀疏索引。

为什么 RAG 不能只有向量
-----------------------
向量擅长语义相似，但对专有名词、药品名、数字、缩写不一定敏感；
BM25 擅长词面匹配，两者互补。v2 的 hybrid 检索会同时召回再融合。

持久化方式：保存 chunks + tokenized corpus，加载时重建 BM25。
这样比 pickle 整个 BM25 对象更稳，也便于检查分词结果。
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.rag.index.tokenize import tokenize
from app.rag.types import Chunk


class BM25Index:
    def __init__(self, chunks: list[Chunk], tokenized: list[list[str]]):
        if len(chunks) != len(tokenized):
            raise ValueError("chunks 与 tokenized 数量不一致")
        self.chunks = chunks
        self.tokenized = tokenized
        # BM25Okapi 对空 corpus 会报错，这里用空列表兜底
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    @classmethod
    def build(cls, chunks: list[Chunk]) -> "BM25Index":
        tokenized = [tokenize(chunk.text) for chunk in chunks]
        return cls(chunks=chunks, tokenized=tokenized)

    def search(self, query: str, top_k: int = 20) -> list[tuple[Chunk, float]]:
        if not self.bm25 or not self.chunks:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        ranked = sorted(enumerate(scores), key=lambda x: float(x[1]), reverse=True)
        results: list[tuple[Chunk, float]] = []
        for index, score in ranked[:top_k]:
            if float(score) <= 0:
                continue
            results.append((self.chunks[index], float(score)))
        return results

    def save(self, index_dir: str | Path) -> None:
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        with (index_dir / "bm25.pkl").open("wb") as f:
            pickle.dump(
                {
                    "chunks": [chunk.to_dict() for chunk in self.chunks],
                    "tokenized": self.tokenized,
                },
                f,
            )
        # 额外保存一份可读的 chunk 列表，便于人工检查
        with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, index_dir: str | Path) -> "BM25Index":
        index_dir = Path(index_dir)
        path = index_dir / "bm25.pkl"
        if not path.exists():
            raise FileNotFoundError(f"BM25 索引不存在：{path}")
        with path.open("rb") as f:
            data = pickle.load(f)
        chunks = [Chunk.from_dict(item) for item in data["chunks"]]
        return cls(chunks=chunks, tokenized=data["tokenized"])
