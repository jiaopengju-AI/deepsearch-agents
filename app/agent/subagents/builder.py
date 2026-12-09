"""
子智能体组装。

v1：保留原来的 Tavily / MySQL / RAGFlow 工具，作为对照组。
v2：网络搜索用 provider 抽象，数据库用 SQLite/MySQL + SQLGuard，
    知识库用本地 RAG，不再依赖 RAGFlow 服务。
"""

from __future__ import annotations

from typing import Any

from app.prompts.registry import PromptSet


def _spec(key: str, prompt_set: PromptSet, tools: list[Any]) -> dict[str, Any]:
    content = prompt_set.sub_agents.get(key, {})
    return {
        "name": content.get("name", key),
        "description": content.get("description", ""),
        "system_prompt": content.get("system_prompt", ""),
        "tools": tools,
    }


def build_subagents(prompt_set: PromptSet) -> list[dict[str, Any]]:
    if prompt_set.version == "v1":
        # v1 基线：保持原工具链，方便做 A/B
        from app.tools.db_tools import (
            execute_sql_query,
            get_table_data,
            list_sql_tables,
        )
        from app.tools.ragflow_tools import create_ask_delete, get_assistant_list
        from app.tools.tavily_tool import internet_search

        return [
            _spec("network", prompt_set, [internet_search]),
            _spec("db", prompt_set, [list_sql_tables, get_table_data, execute_sql_query]),
            _spec("rag", prompt_set, [get_assistant_list, create_ask_delete]),
        ]

    # v2/v3：新工具链
    from app.tools.db import execute_sql_query, get_table_data, list_sql_tables
    from app.tools.knowledge_search import (
        list_knowledge_documents,
        search_knowledge_base,
    )
    from app.tools.search import internet_search

    return [
        _spec("network", prompt_set, [internet_search]),
        _spec("db", prompt_set, [list_sql_tables, get_table_data, execute_sql_query]),
        _spec("rag", prompt_set, [list_knowledge_documents, search_knowledge_base]),
    ]
