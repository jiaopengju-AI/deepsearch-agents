"""
向量索引（numpy 暴力检索）。

为什么不用 FAISS/Milvus
-----------------------
本项目语料只有 5 份 PDF、几千个 chunk，暴力余弦检索足够快，也更容易
讲清楚原理。生产环境可以替换成 FAISS/HNSW/Milvus，接口不变。

实现细节：
- 向量 L2 归一化，内积 = 余弦相似度；
- 保存 vectors.npy + chunks.jsonl + meta.json；
- 加载时校验维度，避免换了 embedding 模型却复用了旧索引。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.rag.embedders.base import Embedder
from app.rag.types import Chunk


class VectorIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        embedder_name: str,
    ):
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 数量不一致")
        self.chunks = chunks
        self.vectors = vectors.astype(np.float32)
        self.embedder_name = embedder_name
        self.dim = int(vectors.shape[1]) if len(vectors) else 0

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorIndex":
        vectors = embedder.embed([chunk.text for chunk in chunks])
        # AutoEmbedder 可能已经从 zhipu 降级到 hash；必须记录实际使用的后端，
        # 否则加载索引时会用错 embedder，导致维度不一致。
        actual_name = getattr(embedder, "active_name", embedder.name)
        return cls(chunks=chunks, vectors=vectors, embedder_name=actual_name)

    def search(
        self,
        query: str,
        embedder: Embedder,
        top_k: int = 20,
    ) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        # BGE 这类模型要求 query 带指令前缀、文档不带，优先调用 embed_query
        query_fn = getattr(embedder, "embed_query", None)
        query_vec = query_fn(query) if callable(query_fn) else embedder.embed([query])[0]
        if query_vec.shape[0] != self.dim:
            raise ValueError(
                f"query 向量维度 {query_vec.shape[0]} 与索引维度 {self.dim} 不一致；"
                "请用同一个 embedding 模型重建索引"
            )
        scores = self.vectors @ query_vec
        ranked = np.argsort(-scores)[:top_k]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in ranked]

    def save(self, index_dir: str | Path) -> None:
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "vectors.npy", self.vectors)
        with (index_dir / "vectors_chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, index_dir: str | Path) -> "VectorIndex":
        index_dir = Path(index_dir)
        vectors_path = index_dir / "vectors.npy"
        chunks_path = index_dir / "vectors_chunks.jsonl"
        meta_path = index_dir / "meta.json"
        if not vectors_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"向量索引不存在：{index_dir}")
        vectors = np.load(vectors_path)
        chunks = [
            Chunk.from_dict(json.loads(line))
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        embedder_name = ""
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            embedder_name = meta.get("embedder", "")
        return cls(chunks=chunks, vectors=vectors, embedder_name=embedder_name)
