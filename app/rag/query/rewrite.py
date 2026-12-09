"""
Query 改写：multi-query / HyDE / step-back。

第一版先实现 multi-query：
- 把用户问题改写成 3 个检索角度；
- 分别检索，再用 RRF 融合。

为什么不直接上 HyDE：
- HyDE 需要先生成假设答案，成本更高，且可能把幻觉带入检索；
- multi-query 更稳、可解释，先验证收益，再决定是否加 HyDE。

如果 LLM 调用失败/限流，直接返回原 query，不影响主链路。
"""

from __future__ import annotations

import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

REWRITE_PROMPT = """你是检索 query 改写器。把用户问题改写成 2-3 个适合文档检索的短查询。
要求：
1. 覆盖不同角度（同义词、上下位词、关键实体）；
2. 不要编造问题中没有的机构/数字；
3. 每个查询不超过 30 字；
4. 只输出 JSON 数组，例如 ["查询1","查询2"]。"""


def _strip_json(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


class MultiQueryRewriter:
    def __init__(self, n: int = 3, cache_size: int = 256):
        self.n = n
        self.cache_size = cache_size
        self._cache: dict[str, list[str]] = {}

    def rewrite(self, query: str) -> list[str]:
        key = query.strip()
        if not key:
            return []
        if key in self._cache:
            return self._cache[key]

        try:
            from app.agent.llm import model

            response = model.invoke(
                [
                    SystemMessage(content=REWRITE_PROMPT),
                    HumanMessage(content=f"用户问题：{query}\n请输出 JSON 数组："),
                ]
            )
            text = response.content if isinstance(response.content, str) else str(response.content)
            variants = json.loads(_strip_json(text))
            if not isinstance(variants, list):
                variants = []
            cleaned: list[str] = []
            for item in variants:
                item = str(item).strip()
                if item and item != query and item not in cleaned:
                    cleaned.append(item)
            result = cleaned[: self.n]
        except Exception as exc:  # noqa: BLE001
            logger.warning("query rewrite 失败，使用原 query：%s", exc)
            result = []

        if len(self._cache) >= self.cache_size:
            self._cache.clear()
        self._cache[key] = result
        return result
