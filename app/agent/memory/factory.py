"""记忆策略工厂。"""

from __future__ import annotations

from functools import lru_cache

from app.agent.memory.strategies.v1_session_buffer import SessionBufferStrategy
from app.agent.memory.strategies.v2_episodic_summary import EpisodicSummaryStrategy
from app.agent.memory.strategies.v3_long_term import LongTermMemoryStrategy
from app.config import get_settings


@lru_cache(maxsize=3)
def get_memory_strategy(version: str | None = None):
    version = (version or get_settings().memory_strategy).lower()
    if version == "v1":
        return SessionBufferStrategy()
    if version == "v2":
        return EpisodicSummaryStrategy()
    if version == "v3":
        return LongTermMemoryStrategy()
    raise ValueError(f"未知记忆策略：{version}")
