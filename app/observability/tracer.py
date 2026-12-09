"""
轻量 JSONL trace。

为什么需要
----------
前端 WebSocket 只展示实时事件，进程结束就没了；评测/排障需要可回放的结构化记录。
这里不做完整 OpenTelemetry，只记录：
- run_start / run_end
- monitor 的工具/子智能体/结果/错误事件
- 时间戳、thread_id、事件类型、数据

存储：`data/traces/{YYYY-MM-DD}/{run_id}.jsonl`
"""

from __future__ import annotations

import json
import threading
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import get_settings


class NullTracer:
    enabled = False

    def write(self, payload: dict[str, Any]) -> None:
        return None

    def finish(self, status: str, **extra: Any) -> None:
        return None

    def close(self) -> None:
        return None


class JsonlTracer(NullTracer):
    enabled = True

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    @classmethod
    def start(
        cls,
        run_id: str,
        *,
        thread_id: str,
        query: str,
        meta: dict[str, Any] | None = None,
    ):
        settings = get_settings()
        if not settings.enable_trace:
            return NullTracer()
        date = datetime.now().strftime("%Y-%m-%d")
        directory = settings.trace_dir / date
        directory.mkdir(parents=True, exist_ok=True)
        tracer = cls(directory / f"{run_id}.jsonl")
        tracer.write(
            {
                "event": "run_start",
                "run_id": run_id,
                "thread_id": thread_id,
                "query": query,
                "meta": meta or {},
            }
        )
        return tracer

    def write(self, payload: dict[str, Any]) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def finish(self, status: str, **extra: Any) -> None:
        self.write({"event": "run_end", "status": status, **extra})

    def close(self) -> None:
        return None


_TRACE_CTX: ContextVar[NullTracer] = ContextVar("trace_ctx", default=NullTracer())


def set_current_tracer(tracer: NullTracer) -> Token:
    return _TRACE_CTX.set(tracer)


def reset_current_tracer(token: Token) -> None:
    _TRACE_CTX.reset(token)


def get_current_tracer() -> NullTracer:
    return _TRACE_CTX.get()
