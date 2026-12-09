"""LLM 重排：让模型直接给候选片段打相关性分。

为什么单独做一个而不是塞进 pipeline：
- 成本/延迟明显高于启发式，必须能用开关关掉；
- 解析会失败（模型可能加解释），需要降级回启发式结果；
- 评测时要和 heuristic / 无重排做对照。

打分方式：一次请求给所有候选（默认最多 12 条、每条截断），要求返回 JSON 数组，
长度与候选数一致，值 0-10。解析失败就原样返回，不抛异常。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.rag.types import RetrievalHit

logger = logging.getLogger(__name__)

PROMPT = """你是检索重排器。给定一个问题和若干候选片段，请判断每个片段对回答问题的有用程度。
评分 0-10：10 表示片段直接包含答案，0 表示完全无关。
只输出 JSON 数组，长度必须等于候选数量，例如 [7, 2, 0, 5]。
不要输出解释。

问题：{query}

候选：
{candidates}
"""


def _snippet(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit] + "…"


class LLMReranker:
    name = "llm"

    def __init__(
        self,
        model: Any | None = None,
        *,
        max_candidates: int = 12,
        snippet_chars: int = 260,
    ):
        self._model = model
        self.max_candidates = max_candidates
        self.snippet_chars = snippet_chars

    @property
    def model(self) -> Any:
        if self._model is None:
            from app.agent.llm import model as default_model

            self._model = default_model
        return self._model

    def _parse(self, text: str, n: int) -> list[float] | None:
        match = re.search(r"\[[^\]]*\]", text)
        if not match:
            return None
        try:
            values = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(values, list) or len(values) != n:
            return None
        scores = []
        for value in values:
            try:
                scores.append(float(value))
            except (TypeError, ValueError):
                return None
        return scores

    def rerank(
        self, query: str, hits: list[RetrievalHit], top_k: int = 5
    ) -> list[RetrievalHit]:
        if not hits:
            return []
        candidates = hits[: self.max_candidates]
        lines = []
        for idx, hit in enumerate(candidates, start=1):
            meta = hit.chunk.metadata
            lines.append(
                f"[{idx}] 《{meta.get('title', '')}》p{meta.get('page', '-')} "
                f"{_snippet(hit.chunk.text, self.snippet_chars)}"
            )
        prompt = PROMPT.format(query=query, candidates="\n".join(lines))
        try:
            response = self.model.invoke(
                [SystemMessage(content=prompt), HumanMessage(content="只输出 JSON 数组。")]
            )
            scores = self._parse(str(response.content), len(candidates))
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM rerank 失败，保留原顺序：%s", exc)
            return hits[:top_k]

        if scores is None:
            logger.warning("LLM rerank 输出无法解析，保留原顺序")
            return hits[:top_k]

        rescored = []
        for hit, score in zip(candidates, scores):
            hit.score = float(score)
            hit.retriever = f"{hit.retriever}+llm_rerank"
            rescored.append(hit)
        rescored.sort(key=lambda h: h.score, reverse=True)
        # 没进候选池的片段直接丢弃：LLM 只对前 N 条打过分
        return rescored[:top_k]
