"""上下文策略接口与通用工具。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)


@dataclass
class CompressionResult:
    messages: list[BaseMessage]
    before_tokens: int
    after_tokens: int
    dropped_turns: int = 0
    truncated_tools: int = 0
    summary_used: bool = False
    report_paths: list[str] = field(default_factory=list)
    recovered_evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "before_tokens": self.before_tokens,
            "after_tokens": self.after_tokens,
            "dropped_turns": self.dropped_turns,
            "truncated_tools": self.truncated_tools,
            "summary_used": self.summary_used,
            "report_paths": self.report_paths,
            "recovered_evidence": self.recovered_evidence,
        }


class ContextStrategy(Protocol):
    name: str

    def compress(
        self,
        messages: list[BaseMessage],
        *,
        max_tokens: int,
        max_tool_tokens: int,
        thread_id: str,
    ) -> CompressionResult: ...

    async def acompress(
        self,
        messages: list[BaseMessage],
        *,
        max_tokens: int,
        max_tool_tokens: int,
        thread_id: str,
    ) -> CompressionResult: ...


class BaseContextStrategy:
    """提供默认异步实现：把同步 compress 放到线程池，避免阻塞事件循环。"""

    name = "base"

    def compress(
        self,
        messages: list[BaseMessage],
        *,
        max_tokens: int,
        max_tool_tokens: int,
        thread_id: str,
    ) -> CompressionResult:
        raise NotImplementedError

    async def acompress(
        self,
        messages: list[BaseMessage],
        *,
        max_tokens: int,
        max_tool_tokens: int,
        thread_id: str,
    ) -> CompressionResult:
        return await asyncio.to_thread(
            self.compress,
            messages,
            max_tokens=max_tokens,
            max_tool_tokens=max_tool_tokens,
            thread_id=thread_id,
        )


def split_turns(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    """按 HumanMessage 切轮次。

    LangGraph 的消息序列是 Human -> AI(tool_calls) -> Tool -> AI(final) -> ...
    按 Human 切可以保证一个 turn 内的 tool_call/tool_result 不被拆散。
    """
    turns: list[list[BaseMessage]] = []
    current: list[BaseMessage] = []
    for message in messages:
        if isinstance(message, HumanMessage) and current:
            turns.append(current)
            current = [message]
        else:
            current.append(message)
    if current:
        turns.append(current)
    return turns


def truncate_tool_messages(
    turn: list[BaseMessage],
    *,
    max_chars: int,
) -> tuple[list[BaseMessage], int]:
    """截断 turn 内的 ToolMessage 内容，返回 (新消息, 截断数量)。"""
    truncated = 0
    result: list[BaseMessage] = []
    for message in turn:
        if isinstance(message, ToolMessage) and isinstance(message.content, str):
            if len(message.content) > max_chars:
                content = (
                    message.content[:max_chars]
                    + f"\n...[tool output truncated, {len(message.content)} chars total]"
                )
                message = message.model_copy(update={"content": content})
                truncated += 1
        result.append(message)
    return result, truncated


def flatten(turns: list[list[BaseMessage]]) -> list[BaseMessage]:
    return [message for turn in turns for message in turn]


def system_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    return [message for message in messages if isinstance(message, SystemMessage)]


def conversation_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    return [message for message in messages if not isinstance(message, SystemMessage)]
