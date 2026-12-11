"""记忆策略工厂。"""

from __future__ import annotations

from functools import lru_cache

from app.agent.memory.strategies.v1_session_buffer import SessionBufferStrategy
from app.agent.memory.strategies.v2_episodic_summary import EpisodicSummaryStrategy
from app.agent.memory.strategies.v3_long_term import LongTermMemoryStrategy
from app.config import get_settings


@lru_cache(maxsize=4)
def get_memory_strategy(version: str | None = None):
    settings = get_settings()
    version = (version or settings.memory_strategy).lower()
    if version == "v1":
        return SessionBufferStrategy()
    if version == "v2":
        return EpisodicSummaryStrategy()
    if version == "v3":
        return LongTermMemoryStrategy()
    if version == "v4":
        from app.agent.memory.manager import MemoryManager
        from app.agent.memory.strategies.v4_semantic import SemanticMemoryStrategy
        from app.rag.embedders.local_bge import LocalBGEEmbedder

        embedder = LocalBGEEmbedder(settings.local_embedding_dir)
        return SemanticMemoryStrategy(MemoryManager(), embedder)
    raise ValueError(f"未知记忆策略：{version}")
