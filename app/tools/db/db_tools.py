"""
数据库查询工具（新实现，v2）。

与旧版 `app/tools/db_tools.py` 的区别：
1. 通过 `DB_BACKEND` 选择 SQLite / MySQL，不再写死 MySQL；
2. 所有 SQL 先过 `sql_guard`，只读、白名单、自动 LIMIT；
3. 返回结构化 JSON（columns/rows/row_count/truncated/sql），方便 Agent 和评测消费；
4. 错误带 `error_code`，模型可以据此决定重试或换查询。

旧文件保留不动，作为 v0 基线；`app/agent/subagents/database_query_agent.py`
的 import 会切到本模块，并保留旧 import 注释。
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from app.api.monitor import monitor
from app.config import get_settings
from app.tools.db.backend import get_backend
from app.tools.db.sql_guard import SQLGuardError


def _dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def _error(code: str, message: str, **extra: Any) -> str:
    return _dump({"ok": False, "error_code": code, "message": message, **extra})


@tool
def list_sql_tables() -> str:
    """
    列出当前数据库中所有可用表、字段名和行数概览。

    这是了解数据库结构的第一步。返回 JSON：
    {"ok": true, "tables": ["drugs", ...], "schema": {"drugs": [{"name": ..., "type": ...}, ...]}}
    """
    monitor.report_tool(tool_name="数据库表结构查询工具：list_sql_tables", args={})
    try:
        backend = get_backend()
        tables = backend.list_tables()
        schema = backend.get_schema()
        # 只给字段名和类型，避免把整份 schema 撑爆上下文
        compact = {
            table: [
                {"name": col["name"], "type": col["type"], "pk": col.get("primary_key", False)}
                for col in columns
            ]
            for table, columns in schema.items()
        }
        return _dump({"ok": True, "tables": tables, "schema": compact})
    except FileNotFoundError as exc:
        return _error("DB_NOT_INITIALIZED", str(exc))
    except Exception as exc:
        return _error("DB_ERROR", f"查询表结构失败：{exc}")


@tool
def get_table_data(table_name: str, limit: int = 20) -> str:
    """
    预览指定表的前 N 行数据（默认 20，最多 100）。

    用于确认字段含义、枚举值和数据格式。返回 JSON：
    {"ok": true, "columns": [...], "rows": [[...]], "row_count": N, "sql": "..."}
    """
    monitor.report_tool(
        tool_name="数据库表数据预览工具：get_table_data",
        args={"table_name": table_name, "limit": limit},
    )
    try:
        result = get_backend().get_table_data(table_name, limit=limit)
        return _dump({"ok": True, **result.to_dict()})
    except SQLGuardError as exc:
        return _error("SQL_GUARD", str(exc))
    except FileNotFoundError as exc:
        return _error("DB_NOT_INITIALIZED", str(exc))
    except Exception as exc:
        return _error("DB_ERROR", f"读取表数据失败：{exc}")


@tool
def execute_sql_query(query: str, max_rows: int = 200) -> str:
    """
    执行一条只读 SQL 查询（SELECT/SHOW/EXPLAIN）。

    安全策略：单条语句、只读、表名白名单、自动 LIMIT、超时中断。
    适合多表关联、筛选、聚合、排序。执行前应先用 list_sql_tables /
    get_table_data 确认表名和字段。

    返回 JSON：
    {"ok": true, "columns": [...], "rows": [[...]], "row_count": N,
     "truncated": false, "sql": "..."}
    """
    monitor.report_tool(
        tool_name="数据库 SQL 查询工具：execute_sql_query",
        args={"query": query, "max_rows": max_rows},
    )
    settings = get_settings()
    try:
        result = get_backend().execute(query, max_rows=min(max_rows, settings.sql_max_rows))
        return _dump({"ok": True, **result.to_dict()})
    except SQLGuardError as exc:
        return _error("SQL_GUARD", str(exc), query=query)
    except FileNotFoundError as exc:
        return _error("DB_NOT_INITIALIZED", str(exc))
    except Exception as exc:
        return _error("DB_ERROR", f"SQL 执行失败：{exc}", query=query)


if __name__ == "__main__":
    # 本地调试：uv run python -m app.tools.db.db_tools
    print(list_sql_tables.invoke({}))
    print(get_table_data.invoke({"table_name": "drugs", "limit": 3}))
    print(
        execute_sql_query.invoke(
            {"query": "SELECT therapeutic_area, COUNT(*) AS cnt FROM drugs GROUP BY therapeutic_area ORDER BY cnt DESC"}
        )
    )
    print(execute_sql_query.invoke({"query": "DROP TABLE drugs"}))
