"""
启发式 rerank：在 RRF 排序基础上，用词面匹配和标题匹配做轻量重排。

为什么先做 heuristic 而不是直接上 LLM rerank：
- LLM rerank 成本/延迟高，需要先证明“有重排收益”；
- heuristic 可解释、零成本，是很好的对照；
- 如果 heuristic 已经能提升，再上 LLM rerank 的边际收益才值得评估。
"""

from __future__ import annotations

from app.rag.index.tokenize import tokenize
from app.rag.types import RetrievalHit


def _terms(text: str) -> set[str]:
    """用与 BM25 相同的分词器。

    早期版本用正则取"连续中文"，整句会被当成一个 token，导致词面覆盖恒为 0，
    重排实际上没生效（评测里 rerank 开/关分数完全一样）。换成 jieba 之后才是真的词级匹配。
    """
    return set(tokenize(text))


class HeuristicReranker:
    name = "heuristic"

    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int = 5) -> list[RetrievalHit]:
        if not hits:
            return []
        query_terms = _terms(query)
        rescored: list[RetrievalHit] = []
        for hit in hits:
            text = hit.chunk.text.lower()
            title = str(hit.chunk.metadata.get("title", "")).lower()
            overlap = sum(1 for term in query_terms if term in text)
            title_bonus = sum(1 for term in query_terms if term in title)
            # RRF 分数通常很小；这里加的是相对 bonus，不改变量纲
            # RRF 分数在 0.01~0.05 量级，bonus 要和它同一量级才可能改变排序
            hit.score = hit.score + overlap * 2e-3 + title_bonus * 6e-3
            hit.retriever = f"{hit.retriever}+heuristic"
            rescored.append(hit)
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored[:top_k]
