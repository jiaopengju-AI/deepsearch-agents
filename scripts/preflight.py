"""
本地环境预检。

面试/换电脑/换模型时先跑这个，避免“Agent 跑不起来但不知道卡在哪”。
检查项：
1. .env 关键变量是否存在（只显示是否设置，不打印密钥）；
2. chat completion 是否可用；
3. 模型是否支持 function calling；
4. embedding 是否可用（失败只警告，可降级 hash）；
5. SQLite/MySQL 是否可连；
6. RAG 索引是否存在；
7. 搜索 provider 是否可用。

用法：
    uv run python scripts/preflight.py
    uv run python scripts/preflight.py --skip-llm
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

from app.config import get_settings  # noqa: E402

OK = "OK"
WARN = "WARN"
FAIL = "FAIL"


def _mask(value: str | None) -> str:
    if not value:
        return "<missing>"
    if len(value) <= 8:
        return "***"
    return f"{value[:4]}...{value[-4:]}"


def check_env() -> list[tuple[str, str, str]]:
    required = ["OPENAI_API_KEY", "OPENAI_BASE_URL", "LLM_QWEN_MAX"]
    rows = []
    for name in required:
        value = os.getenv(name)
        rows.append((name, OK if value else FAIL, _mask(value)))
    for name in ["TAVILY_API_KEY", "RAGFLOW_API_KEY", "RAGFLOW_API_URL"]:
        value = os.getenv(name)
        rows.append((name, OK if value and "your-" not in value else WARN, _mask(value)))
    return rows


def check_llm(skip: bool) -> list[tuple[str, str, str]]:
    if skip:
        return [("LLM", WARN, "skipped")]

    from openai import OpenAI

    settings = get_settings()
    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        timeout=60,
        max_retries=1,
    )
    rows: list[tuple[str, str, str]] = []

    try:
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": "只回复 OK"}],
            temperature=0,
            max_tokens=8,
        )
        rows.append(("chat", OK, repr(response.choices[0].message.content)))
    except Exception as exc:  # noqa: BLE001
        rows.append(("chat", FAIL, f"{type(exc).__name__}: {str(exc)[:160]}"))
        return rows

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "查询城市天气",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    try:
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": "北京天气怎么样？请调用工具。"}],
            tools=tools,
            tool_choice="auto",
            temperature=0,
            max_tokens=80,
        )
        calls = response.choices[0].message.tool_calls
        rows.append(("tool_calling", OK if calls else WARN, str(calls)[:200]))
    except Exception as exc:  # noqa: BLE001
        rows.append(("tool_calling", FAIL, f"{type(exc).__name__}: {str(exc)[:160]}"))

    try:
        response = client.embeddings.create(
            model=settings.embedding_model,
            input=["预检文本"],
        )
        rows.append(("embedding", OK, f"dim={len(response.data[0].embedding)}"))
    except Exception as exc:  # noqa: BLE001
        rows.append(
            (
                "embedding",
                WARN,
                f"{type(exc).__name__}: 可改用 EMBEDDING_BACKEND=hash；{str(exc)[:120]}",
            )
        )
    return rows


def check_data() -> list[tuple[str, str, str]]:
    from app.config import get_settings

    settings = get_settings()
    rows: list[tuple[str, str, str]] = []

    try:
        from app.tools.db import get_backend

        backend = get_backend()
        tables = backend.list_tables()
        rows.append(("db", OK, f"{settings.db_backend}: {tables}"))
    except Exception as exc:  # noqa: BLE001
        rows.append(
            (
                "db",
                FAIL,
                f"{type(exc).__name__}: {str(exc)[:160]}；先跑 scripts/init_local_db.py",
            )
        )

    meta = settings.rag_index_dir / "meta.json"
    if meta.exists():
        import json

        data = json.loads(meta.read_text(encoding="utf-8"))
        rows.append(
            (
                "rag_index",
                OK,
                f"chunks={data.get('chunk_count')} embedder={data.get('embedder')} version={data.get('version')}",
            )
        )
    else:
        rows.append(
            (
                "rag_index",
                FAIL,
                f"不存在：{meta}；先跑 app.rag.ingest",
            )
        )

    try:
        from app.tools.search.fixture_provider import FixtureSearchProvider

        results = FixtureSearchProvider().search("机器人", max_results=1)
        rows.append(("search_fixture", OK if results else WARN, f"{len(results)} results"))
    except Exception as exc:  # noqa: BLE001
        rows.append(("search_fixture", WARN, str(exc)[:160]))

    return rows


def print_rows(title: str, rows: list[tuple[str, str, str]]) -> bool:
    print(f"\n[{title}]")
    all_ok = True
    for name, status, detail in rows:
        if status == FAIL:
            all_ok = False
        print(f"  {status:4s} {name:18s} {detail}")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()

    ok = True
    ok &= print_rows("ENV", check_env())
    ok &= print_rows("DATA", check_data())
    ok &= print_rows("LLM", check_llm(args.skip_llm))

    print("\n结论：", "全部通过" if ok else "有 FAIL 项，请按提示处理")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
