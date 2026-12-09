"""
v1 记忆：会话缓冲。

只保存同一 thread 的最近消息，不做跨会话检索、不做摘要。
它解决的是“进程重启后同一会话还能接着聊”，不是“记住用户”。

对照价值：v2/v3 的跨会话能力要和它比，而不是和“没有记忆”比。
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings


class SessionBufferStrategy:
    name = "v1_session_buffer"

    def __init__(self, db_path: str | Path | None = None):
        settings = get_settings()
        self.db_path = Path(db_path or settings.memory_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=10,
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS session_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_thread ON session_messages(thread_id, id)"
        )
        self._conn.commit()

    def append(self, user_id: str, thread_id: str, role: str, content: str) -> None:
        self._conn.execute(
            "INSERT INTO session_messages(user_id, thread_id, role, content, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                user_id,
                thread_id,
                role,
                content,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self._conn.commit()

    def read_for_task(
        self,
        user_id: str,
        thread_id: str,
        query: str,
        *,
        max_chars: int = 1200,
    ) -> str:
        rows = self._conn.execute(
            "SELECT role, content FROM session_messages "
            "WHERE user_id = ? AND thread_id = ? ORDER BY id DESC LIMIT 6",
            (user_id, thread_id),
        ).fetchall()
        if not rows:
            return ""
        lines = ["<session_memory>"]
        used = 0
        for role, content in reversed(rows):
            line = f"[{role}] {content[:300]}"
            if used + len(line) > max_chars:
                break
            lines.append(line)
            used += len(line)
        lines.append("</session_memory>")
        return "\n".join(lines)

    def write_from_task(
        self,
        user_id: str,
        thread_id: str,
        *,
        task_query: str,
        final_answer: str,
        artifacts: list[str] | None = None,
        transcript: str = "",
    ) -> None:
        self.append(user_id, thread_id, "user", task_query)
        suffix = f"\n已生成：{', '.join(artifacts)}" if artifacts else ""
        self.append(user_id, thread_id, "assistant", final_answer[:2000] + suffix)

    def list_memories(self, user_id: str):
        return []

    def forget(self, memory_id: str) -> None:
        return None

    def close(self) -> None:
        self._conn.close()
