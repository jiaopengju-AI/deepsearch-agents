"""
v2 记忆：会话摘要（episodic）。

任务结束后抽取一条“这次做了什么、结论是什么、产物是什么”的记忆；
下次同一用户的新任务可以检索到它。

它比 v1 多了跨会话能力，但只记“任务级摘要”，不记用户偏好/稳定事实。
"""

from __future__ import annotations

from app.agent.memory.manager import MemoryManager


class EpisodicSummaryStrategy:
    name = "v2_episodic_summary"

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
            episodic_only=True,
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
            episodic_only=True,
        )

    def list_memories(self, user_id: str):
        return self.manager.list_memories(user_id)

    def forget(self, memory_id: str) -> None:
        self.manager.forget(memory_id)

    def close(self) -> None:
        self.manager.close()
