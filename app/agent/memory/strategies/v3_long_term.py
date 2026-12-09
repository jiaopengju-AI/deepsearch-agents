"""
v3 记忆：多类型长期记忆。

- profile / semantic / episodic / procedural 四类；
- 抽取 -> 去重 -> 冲突（supersede）-> TTL -> 检索注入；
- 提供 list/forget，方便前端做“记忆面板”。
"""

from __future__ import annotations

from app.agent.memory.manager import MemoryManager


class LongTermMemoryStrategy:
    name = "v3_long_term"

    def __init__(self, manager: MemoryManager | None = None):
        self.manager = manager or MemoryManager()

    def read_for_task(
        self,
        user_id: str,
        thread_id: str,
        query: str,
        *,
        max_chars: int = 1200,
    ) -> str:
        return self.manager.read_for_task(
            user_id,
            query,
            max_chars=max_chars,
        )

    def write_from_task(
        self,
        user_id: str,
        thread_id: str,
        *,
        task_query: str,
        final_answer: str,
        artifacts: list[str] | None = None,
        transcript: str = "",
    ) -> list:
        return self.manager.write_from_task(
            user_id,
            thread_id,
            task_query=task_query,
            final_answer=final_answer,
            artifacts=artifacts,
            transcript=transcript,
        )

    def list_memories(self, user_id: str):
        return self.manager.list_memories(user_id)

    def forget(self, memory_id: str) -> None:
        self.manager.forget(memory_id)

    def close(self) -> None:
        self.manager.close()
