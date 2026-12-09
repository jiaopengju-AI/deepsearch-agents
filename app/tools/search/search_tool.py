"""
网络搜索工具（v2）。

保留原工具名 `internet_search`，避免提示词/子智能体大改；内部改成：
- provider 抽象（tavily / fixture / duckduckgo 预留）；
- 返回结构化 JSON，而不是原始 dict；
- Tavily 失败时自动降级到 fixture，保证 demo 不中断；
- 结果裁剪，避免把整页网页塞进上下文。
"""

from __future__ import annotations

import json
import os
from typing import Any, Literal

from langchain_core.tools import tool

from app.api.monitor import monitor
from app.config import get_settings
from app.tools.search.base import SearchProvider


def _dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def _get_provider() -> tuple[SearchProvider, str]:
    settings = get_settings()
    backend = settings.search_backend.lower()
    has_tavily_key = bool(os.getenv("TAVILY_API_KEY"))

    if backend == "fixture":
        from app.tools.search.fixture_provider import FixtureSearchProvider

        return FixtureSearchProvider(), "fixture"

    if backend == "auto" and not has_tavily_key:
        from app.tools.search.fixture_provider import FixtureSearchProvider

        return FixtureSearchProvider(), "fixture(auto-no-key)"

    from app.tools.search.tavily_provider import TavilySearchProvider

    return TavilySearchProvider(), "tavily"


@tool
def internet_search(
    query: str,
    topic: Literal["news", "finance", "general"] = "general",
    max_results: int = 5,
    include_raw_content: bool = False,
) -> str:
    """
    检索互联网公开信息（新闻、政策、行业资料、产品信息）。

    只用于外部公开网页，不用于业务数据库或本地私有知识库。
    复杂问题建议拆成 2-4 个角度分别检索。

    返回 JSON：
    {"ok": true, "provider": "tavily|fixture", "results": [
      {"title": ..., "url": ..., "content": ..., "score": ...}
    ]}
    如果 provider=fixture，说明当前是离线演示数据，回答时要注明。
    """
    monitor.report_tool(
        tool_name="网络搜索工具：internet_search",
        args={
            "query": query,
            "topic": topic,
            "max_results": max_results,
            "include_raw_content": include_raw_content,
        },
    )
    settings = get_settings()
    provider, provider_label = _get_provider()

    try:
        results = provider.search(
            query,
            topic=topic,
            max_results=max_results or settings.search_max_results,
            include_raw_content=include_raw_content,
        )
        # 裁剪正文，避免单条网页撑爆上下文；完整内容可通过 more 查询
        compact = []
        for item in results:
            content = item.content or ""
            compact.append(
                {
                    **item.to_dict(),
                    "content": content[:1200],
                    "content_truncated": len(content) > 1200,
                }
            )
        payload = {
            "ok": True,
            "provider": provider.name,
            "provider_label": provider_label,
            "results": compact,
        }
        if provider.name == "fixture":
            payload["warning"] = (
                "当前是离线 fixture 演示数据。只能复述 results 中的内容；"
                "禁止补充模型记忆中的机构、数字、预测或市场规模。"
            )
        return _dump(payload)
    except Exception as exc:  # noqa: BLE001
        # Tavily 失败 -> fixture 兜底，保证本地 demo 可继续
        try:
            from app.tools.search.fixture_provider import FixtureSearchProvider

            fallback = FixtureSearchProvider()
            results = fallback.search(query, max_results=max_results)
            return _dump(
                {
                    "ok": True,
                    "provider": "fixture",
                    "provider_label": f"fixture(fallback-after-{provider.name}-error)",
                    "error": str(exc),
                    "results": [item.to_dict() for item in results],
                }
            )
        except Exception as fallback_exc:  # noqa: BLE001
            return _dump(
                {
                    "ok": False,
                    "error_code": "SEARCH_ERROR",
                    "message": f"{provider.name} 失败：{exc}；fixture 兜底也失败：{fallback_exc}",
                }
            )


if __name__ == "__main__":
    print(internet_search.invoke({"query": "2026 年机器人行业趋势", "max_results": 3}))
