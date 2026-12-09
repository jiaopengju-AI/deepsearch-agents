"""
v2 上下文策略：滑动窗口 + 工具输出截断 + LLM 摘要旧历史。

与 v1 的区别：
- v1 直接丢旧 turn；
- v2 把旧 turn 压成一段“保留实体/数字/引用/未解决问题”的摘要。

摘要 prompt 的关键约束（面试可以讲）：
1. 只压缩，不新增事实；
2. 数字、日期、机构、引用 ID 必须原样保留；
3. 未解决问题和已生成文件要保留；
4. 输出长度上限，避免摘要本身撑爆上下文。

风险：摘要可能丢关键细节；需要 needle 评测，不能只看 token 降幅。
"""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent.context.strategies.base import (
    BaseContextStrategy,
    CompressionResult,
    conversation_messages,
    flatten,
    split_turns,
    system_messages,
    truncate_tool_messages,
)

logger = logging.getLogger(__name__)

SUMMARY_SYSTEM_PROMPT = """你是上下文压缩器。把给定的历史对话压缩成一段不超过 400 字的中文摘要。
必须保留：
- 用户目标/约束；
- 所有关键数字、日期、机构名、专有名词；
- 引用 ID（如 [S1]）和来源（文档/页码/URL/表名）；
- 已生成的文件名；
- 未解决问题。
不要新增任何事实，不要编造数字。只输出摘要正文。"""


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _render_transcript(turns: list[list[BaseMessage]], max_chars: int = 12000) -> str:
    lines: list[str] = []
    for turn in turns:
        for message in turn:
            if isinstance(message, HumanMessage):
                role = "用户"
            elif isinstance(message, AIMessage):
                role = "助手"
            elif isinstance(message, ToolMessage):
                role = f"工具[{message.name or ''}]"
            else:
                role = type(message).__name__
            text = _message_text(message).strip()
            if text:
                lines.append(f"[{role}] {text}")
    transcript = "\n".join(lines)
    if len(transcript) > max_chars:
        # 保留开头和结尾：开头通常是目标和约束，结尾是最近进展
        head = transcript[: max_chars // 2]
        tail = transcript[-max_chars // 2 :]
        transcript = head + "\n...[中间省略]...\n" + tail
    return transcript


class LLMSummarizeStrategy(BaseContextStrategy):
    name = "v2_llm_summarize"

    def __init__(self, keep_turns: int = 4):
        self.keep_turns = keep_turns

    def _summarize(self, turns: list[list[BaseMessage]]) -> str | None:
        if not turns:
            return None
        transcript = _render_transcript(turns)
        try:
            from app.agent.llm import model

            response = model.invoke(
                [
                    SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
                    HumanMessage(content=f"历史对话：\n{transcript}\n\n请输出摘要："),
                ]
            )
            text = _message_text(response).strip()
            return text or None
        except Exception as exc:  # noqa: BLE001
            logger.warning("上下文摘要失败，降级为截断：%s", exc)
            return None

    def compress(
        self,
        messages: list[BaseMessage],
        *,
        max_tokens: int,
        max_tool_tokens: int,
        thread_id: str,
    ) -> CompressionResult:
        from app.agent.context.token_counter import count_message_tokens

        before = count_message_tokens(messages)
        system = system_messages(messages)
        turns = split_turns(conversation_messages(messages))

        max_chars = max(200, max_tool_tokens * 2)
        processed: list[list[BaseMessage]] = []
        truncated_count = 0
        for turn in turns:
            new_turn, count = truncate_tool_messages(turn, max_chars=max_chars)
            processed.append(new_turn)
            truncated_count += count

        # 只有超预算才摘要；短对话直接返回，避免每次模型调用都多一次 LLM 请求。
        if before <= max_tokens:
            result_messages = system + flatten(processed)
            return CompressionResult(
                messages=result_messages,
                before_tokens=before,
                after_tokens=count_message_tokens(result_messages),
                truncated_tools=truncated_count,
            )

        old_turns = processed[: -self.keep_turns] if len(processed) > self.keep_turns else []
        recent = processed[-self.keep_turns :] if processed else []
        summary = self._summarize(old_turns) if old_turns else None

        prefix: list[BaseMessage] = []
        if summary:
            prefix = [SystemMessage(content=f"<conversation_summary>\n{summary}\n</conversation_summary>")]

        result_messages = system + prefix + flatten(recent)
        dropped = 0
        while count_message_tokens(result_messages) > max_tokens and len(recent) > 1:
            recent = recent[1:]
            dropped += 1
            result_messages = system + prefix + flatten(recent)

        return CompressionResult(
            messages=result_messages,
            before_tokens=before,
            after_tokens=count_message_tokens(result_messages),
            dropped_turns=len(old_turns) + dropped,
            truncated_tools=truncated_count,
            summary_used=bool(summary),
        )
