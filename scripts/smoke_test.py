"""
组件级 smoke test：不调用 LLM，验证本地数据链路。

用法：
    uv run python scripts/smoke_test.py
    uv run python scripts/smoke_test.py --agent   # 额外跑一次端到端 Agent（会调用模型）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def check(name: str, fn) -> bool:
    try:
        detail = fn()
        print(f"  OK   {name:22s} {detail}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL {name:22s} {type(exc).__name__}: {str(exc)[:200]}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", action="store_true")
    args = parser.parse_args()
    ok = True

    print("[DB]")
    ok &= check(
        "list_tables",
        lambda: __import__("app.tools.db", fromlist=["get_backend"]).get_backend().list_tables(),
    )
    ok &= check(
        "sql_guard_blocks_drop",
        lambda: _expect_guard_error("DROP TABLE drugs"),
    )
    ok &= check(
        "sql_guard_adds_limit",
        lambda: __import__("app.tools.db", fromlist=["get_backend"]).get_backend().execute("SELECT * FROM drugs").sql,
    )

    print("[RAG]")
    ok &= check("index_meta", lambda: _rag_meta())
    ok &= check(
        "search",
        lambda: [
            (hit.get("title"), hit.get("page"))
            for hit in __import__("app.rag.pipeline", fromlist=["get_pipeline"]).get_pipeline("v2").search_payload("数字人直播政策", top_k=3)["results"]
        ],
    )

    print("[SEARCH]")
    ok &= check(
        "fixture",
        lambda: __import__("app.tools.search", fromlist=["internet_search"]).internet_search.invoke({"query": "机器人", "max_results": 2})[:200],
    )

    print("[PROMPTS]")
    ok &= check("prompt_v2", lambda: _prompt_check())

    if args.agent:
        print("[AGENT]")
        ok &= check("end_to_end", lambda: _agent_smoke())

    print("\n结果：", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


def _expect_guard_error(sql: str) -> str:
    from app.tools.db.sql_guard import SQLGuardError, validate_readonly_sql

    try:
        validate_readonly_sql(sql, dialect="sqlite", allowed_tables=["drugs"])
    except SQLGuardError as exc:
        return f"blocked: {exc}"
    raise AssertionError("SQL 没有被拦截")


def _rag_meta() -> dict:
    from app.config import get_settings

    meta = json.loads((get_settings().rag_index_dir / "meta.json").read_text(encoding="utf-8"))
    return {"chunks": meta.get("chunk_count"), "embedder": meta.get("embedder")}


def _prompt_check() -> str:
    from app.prompts.registry import get_prompt_set

    prompt_set = get_prompt_set("v2")
    return f"version={prompt_set.version} subagents={list(prompt_set.sub_agents)}"


def _agent_smoke() -> str:
    import asyncio

    from app.agent.builder import close_checkpointer
    from app.agent.main_agent import run_deep_agent

    async def _run() -> str:
        await run_deep_agent(
            "查询2026年机器人行业趋势，生成Markdown文件",
            "smoke_cli",
        )
        await close_checkpointer()
        return "agent finished"

    return asyncio.run(_run())


if __name__ == "__main__":
    main()
