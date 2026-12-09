"""
离线搜索 fixture：没有 Tavily key 或网络不可用时，返回固定结果。

这不是“假装联网”，而是为了让 demo 和评测可复现：
- 固定 query -> 固定结果，排除网络波动；
- 在文档里明确标注 `provider=fixture`，面试时主动说明这是降级方案。

fixture JSON 结构：
{
  "keywords": ["机器人", "机器人行业"],
  "results": [{"title": "...", "url": "...", "content": "..."}]
}
"""

from __future__ import annotations

import json
from pathlib import Path

from app.config import get_settings
from app.tools.search.base import SearchResult


class FixtureSearchProvider:
    name = "fixture"

    def __init__(self, fixture_dir: str | Path | None = None):
        self.fixture_dir = Path(fixture_dir or get_settings().fixture_dir)
        self._items: list[dict] | None = None

    def _load(self) -> list[dict]:
        if self._items is not None:
            return self._items
        items: list[dict] = []
        if self.fixture_dir.exists():
            for path in sorted(self.fixture_dir.glob("*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(data, list):
                        items.extend(data)
                    elif isinstance(data, dict):
                        items.append(data)
                except Exception:
                    continue
        self._items = items
        return items

    def search(
        self,
        query: str,
        *,
        topic: str = "general",
        max_results: int = 5,
        include_raw_content: bool = False,
    ) -> list[SearchResult]:
        query_lower = query.lower()
        scored: list[tuple[int, dict]] = []
        for item in self._load():
            keywords = [str(k).lower() for k in item.get("keywords", [])]
            score = sum(1 for kw in keywords if kw and kw in query_lower)
            scored.append((score, item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        chosen = [item for score, item in scored if score > 0] or [item for _, item in scored]
        results: list[SearchResult] = []
        for item in chosen[:max_results]:
            for result in item.get("results", [])[:max_results]:
                results.append(
                    SearchResult(
                        title=str(result.get("title", "")),
                        url=str(result.get("url", "")),
                        content=str(result.get("content", "")),
                        score=float(result.get("score", 0.0)),
                        source="fixture",
                    )
                )
                if len(results) >= max_results:
                    break
            if len(results) >= max_results:
                break
        return results
