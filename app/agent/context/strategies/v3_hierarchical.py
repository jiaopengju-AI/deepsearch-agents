"""
v3 上下文策略：分层上下文（结构化证据 + 原文落盘）。

思路：
- 工作上下文只保留“用户目标 + 证据表 + 未解决问题 + 最近 2 轮”；
- 旧对话原文保存到 data/context/{thread_id}/，消息里留 handle；
- 证据表用 JSON 结构化，比自由文本摘要更不容易丢数字/引用。

这和“把所有历史压成一段摘要”的区别：
- 摘要是一段文本，模型可能忘记其中某句；
- 证据表是可枚举、可引用的结构，后续可以直接转成 citation。

风险：
- LLM 抽取可能漏/错；需要 needle 评测；
- JSON 解析失败要降级到 v2；
- 原文落盘要有清理策略（TTL/容量）。
"""

from __future__ import annotations

import json
import logging
import re

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.agent.context.evidence_store import EvidenceStore
from app.agent.context.strategies.base import (
    BaseContextStrategy,
    CompressionResult,
    conversation_messages,
    flatten,
    split_turns,
    system_messages,
    truncate_tool_messages,
)
from app.agent.context.strategies.v2_llm_summarize import (
    LLMSummarizeStrategy,
    _message_text,
    _render_transcript,
)

logger = logging.getLogger(__name__)

EXTRACT_SYSTEM_PROMPT = """你是研究上下文的结构化抽取器。请从历史对话中抽取 JSON：
{
  "user_goal": "用户当前目标，一句话",
  "facts": [
    {"fact": "对话中明确出现的事实/数字", "source": "文档/URL/表名/工具", "citation": "S1 或 URL 或空"}
  ],
  "open_questions": ["尚未解决的问题"]
}
规则：
1. 只抽取对话中明确出现的内容，禁止编造；
2. 数字、日期、机构名、引用 ID 原样保留；
3. facts 最多 12 条，优先保留能支撑最终结论的；
4. 只输出 JSON，不要 Markdown 代码围栏。"""


def _parse_json(text: str) -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


class HierarchicalStrategy(BaseContextStrategy):
    name = "v3_hierarchical"

    def __init__(self, keep_turns: int = 2):
        self.keep_turns = keep_turns
        self.store = EvidenceStore()
        self._fallback = LLMSummarizeStrategy(keep_turns=keep_turns)

    def _extract(self, turns, thread_id: str) -> tuple[str | None, str | None]:
        if not turns:
            return None, None
        transcript = _render_transcript(turns)
        # 原文落盘，消息里只留路径
        report_path = self.store.save(thread_id, transcript, label="history")
        try:
            from app.agent.llm import model

            response = model.invoke(
                [
                    SystemMessage(content=EXTRACT_SYSTEM_PROMPT),
                    HumanMessage(content=f"历史对话：\n{transcript}\n\n请输出 JSON："),
                ]
            )
            data = _parse_json(_message_text(response))
            if not data:
                return None, report_path
            return json.dumps(data, ensure_ascii=False, indent=2), report_path
        except Exception as exc:  # noqa: BLE001
            logger.warning("结构化抽取失败：%s", exc)
            return None, report_path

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
        processed = []
        truncated_count = 0
        for turn in turns:
            new_turn, count = truncate_tool_messages(turn, max_chars=max_chars)
            processed.append(new_turn)
            truncated_count += count

        # 只有超预算才做结构化抽取；短对话直接返回。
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

        structured, report_path = self._extract(old_turns, thread_id)
        summary_used = structured is not None
        prefix: list[BaseMessage] = []
        if structured:
            prefix = [
                SystemMessage(
                    content=(
                        "<structured_context>\n"
                        f"{structured}\n"
                        f"</structured_context>\n"
                        f"原始历史已保存：{report_path}（需要细节时可回读）"
                    )
                )
            ]
        elif old_turns:
            # 降级：用 v2 的自由文本摘要
            fallback = self._fallback.compress(
                messages,
                max_tokens=max_tokens,
                max_tool_tokens=max_tool_tokens,
                thread_id=thread_id,
            )
            return CompressionResult(
                messages=fallback.messages,
                before_tokens=before,
                after_tokens=fallback.after_tokens,
                dropped_turns=len(old_turns),
                truncated_tools=truncated_count,
                summary_used=fallback.summary_used,
                report_paths=[report_path] if report_path else [],
            )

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
            summary_used=summary_used,
            report_paths=[report_path] if report_path else [],
        )
