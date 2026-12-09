"""Tavily 搜索 provider：带超时、异常归一化。"""

from __future__ import annotations

import os

from app.tools.search.base import SearchResult


class TavilySearchProvider:
    name = "tavily"

    def __init__(self, timeout: float = 30.0):
        from tavily import TavilyClient

        self.timeout = timeout
        self.client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

    def search(
        self,
        query: str,
        *,
        topic: str = "general",
        max_results: int = 5,
        include_raw_content: bool = False,
    ) -> list[SearchResult]:
        payload = self.client.search(
            query=query,
            topic=topic,
            max_results=max_results,
            include_raw_content=include_raw_content,
            timeout=self.timeout,
        )
        results: list[SearchResult] = []
        for item in payload.get("results", [])[:max_results]:
            results.append(
                SearchResult(
                    title=str(item.get("title", "")),
                    url=str(item.get("url", "")),
                    content=str(item.get("content") or item.get("raw_content") or ""),
                    score=float(item.get("score", 0.0) or 0.0),
                    source="tavily",
                )
            )
        return results
