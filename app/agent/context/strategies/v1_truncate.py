"""
v1 上下文策略：滑动窗口 + 工具输出截断。

做法：
1. 按 Human 切 turn，保证 AI(tool_calls) 和 Tool 结果不被拆散；
2. 每个 ToolMessage 超过 max_tool_tokens 对应字符数就截断；
3. 只保留最近 keep_turns 轮；
4. 如果仍然超过 max_tokens，继续从最旧的 turn 开始丢。

优点：零额外 LLM 调用、延迟低、成本低。
缺点：直接丢历史，早期关键事实会消失；适合短任务/强实时场景。

这是后续 v2/v3 的对照组。
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage

from app.agent.context.strategies.base import (
    BaseContextStrategy,
    CompressionResult,
    conversation_messages,
    flatten,
    split_turns,
    system_messages,
    truncate_tool_messages,
)
from app.agent.context.token_counter import count_message_tokens


class TruncateStrategy(BaseContextStrategy):
    name = "v1_truncate"

    def __init__(self, keep_turns: int = 6):
        self.keep_turns = keep_turns

    def compress(
        self,
        messages: list[BaseMessage],
        *,
        max_tokens: int,
        max_tool_tokens: int,
        thread_id: str,
    ) -> CompressionResult:
        before = count_message_tokens(messages)
        system = system_messages(messages)
        turns = split_turns(conversation_messages(messages))

        max_chars = max(200, max_tool_tokens * 2)
        truncated_count = 0
        processed: list[list[BaseMessage]] = []
        for turn in turns:
            new_turn, count = truncate_tool_messages(turn, max_chars=max_chars)
            processed.append(new_turn)
            truncated_count += count

        # 未超预算时不做“主动丢弃”，只做工具输出截断。
        # 这样不会为了“策略”而改变正常短对话，也避免每轮都触发摘要。
        if before <= max_tokens:
            result_messages = system + flatten(processed)
            return CompressionResult(
                messages=result_messages,
                before_tokens=before,
                after_tokens=count_message_tokens(result_messages),
                truncated_tools=truncated_count,
            )

        dropped = 0
        recent = processed[-self.keep_turns :] if processed else []
        dropped += max(0, len(processed) - len(recent))

        result_messages = system + flatten(recent)
        # 仍超预算：从最旧的 turn 丢，至少保留最后一轮
        while count_message_tokens(result_messages) > max_tokens and len(recent) > 1:
            recent = recent[1:]
            dropped += 1
            result_messages = system + flatten(recent)

        return CompressionResult(
            messages=result_messages,
            before_tokens=before,
            after_tokens=count_message_tokens(result_messages),
            dropped_turns=dropped,
            truncated_tools=truncated_count,
        )
