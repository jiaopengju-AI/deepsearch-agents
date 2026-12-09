"""
记忆抽取：从一次任务中提炼“值得长期记住”的内容。

不是什么都要记：
- 用户偏好（profile）
- 稳定事实（semantic）
- 任务结论/来源/产物（episodic）
- 做事方式（procedural）

不记：临时查询、一次性数字、密钥、个人敏感信息、模型自己的推测。
"""

from __future__ import annotations

import json
import logging
import re

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.agent.memory.schemas import ExtractionResult, MemoryCandidate

logger = logging.getLogger(__name__)

EXTRACT_PROMPT = """你是长期记忆抽取器。请从一次任务记录中抽取“未来还会用到”的记忆。

只允许四类：
1. profile：用户偏好/角色/输出习惯（例如“偏好表格”“关注金融行业”）
2. semantic：稳定事实（例如“公司使用 MySQL 8.0”“报告需要 PDF”）
3. episodic：本次任务的结论、关键来源、产物（例如“分析了2026电商AI趋势，引用白皮书p13”）
4. procedural：用户要求的做事方式（例如“先生成 Markdown 再转 PDF”）

不要抽取：
- 一次性查询结果、临时数字；
- 密钥、身份证、手机号等敏感信息；
- 模型推测或没有依据的内容；
- 重复/同义的内容。

最多 5 条。置信度 0-1，重要度 0-1；ttl_days 可为 null。
只输出 JSON：
{"memories":[{"type":"profile|semantic|episodic|procedural","content":"...","confidence":0.8,"importance":0.6,"ttl_days":null,"tags":["..."]}]}"""


# 这些内容是在描述“记忆/提示词/本次任务”本身，不是可复用的用户事实。
# 不拦的话，模型会把“用户使用了记忆系统”“回答时需要引用记忆”写进长期记忆，
# 造成记忆污染。
_META_MARKERS = (
    "记忆系统",
    "标记为[M",
    "引用记忆",
    "记忆中的信息",
    "系统提示",
    "prompt",
    "上下文压缩",
    "工具本身",
    "根据之前的偏好",
    "回答问题时需要",
)

_PII_RE = re.compile(r"1[3-9]\d{9}|\d{17}[\dXx]")


def is_low_quality(content: str) -> bool:
    text = content.strip()
    if len(text) < 4:
        return True
    if any(marker in text for marker in _META_MARKERS):
        return True
    if _PII_RE.search(text):
        return True
    return False


def _strip_json(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def _message_text(message: BaseMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return str(message.content)


class MemoryExtractor:
    def __init__(self, max_transcript_chars: int = 6000):
        self.max_transcript_chars = max_transcript_chars

    def extract(
        self,
        *,
        task_query: str,
        final_answer: str,
        artifacts: list[str] | None = None,
        transcript: str = "",
    ) -> list[MemoryCandidate]:
        artifacts = artifacts or []
        transcript = transcript[-self.max_transcript_chars :]
        user_content = (
            f"用户任务：\n{task_query}\n\n"
            f"最终回答（截断）：\n{final_answer[:3000]}\n\n"
            f"生成文件：{', '.join(artifacts) or '无'}\n\n"
            f"任务过程（截断）：\n{transcript or '无'}\n\n"
            "请输出 JSON。"
        )
        try:
            from app.agent.llm import model

            response = model.invoke(
                [
                    SystemMessage(content=EXTRACT_PROMPT),
                    HumanMessage(content=user_content),
                ]
            )
            raw = _strip_json(_message_text(response))
            data = json.loads(raw)
            result = ExtractionResult.model_validate(data)
            # 过滤明显太短/敏感的内容
            return [
                item
                for item in result.memories
                if not is_low_quality(item.content) and "sk-" not in item.content
            ][:5]
        except Exception as exc:  # noqa: BLE001
            logger.warning("记忆抽取失败：%s", exc)
            return []
