"""
记忆管理器：读/写/去重/冲突/遗忘。

版本对应：
- v1 `SessionBufferStrategy`：只做同 thread 的会话缓冲；
- v2 `EpisodicSummaryStrategy`：任务后写一条 episodic 摘要，跨会话可读；
- v3 `LongTermMemoryStrategy`：多类型抽取 + 去重 + 冲突 + TTL + 检索。

这一层不绑定 SQLite：`MemoryStore` 可以换成 Redis/Postgres。
"""

from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher

from app.agent.memory.extractor import MemoryExtractor, is_low_quality
from app.agent.memory.retriever import MemoryRetriever
from app.agent.memory.scope import is_temporary_history, is_temporary_instruction
from app.rag.index.tokenize import tokenize
from app.agent.memory.schemas import (
    MemoryCandidate,
    MemoryItem,
    MemoryQuery,
    MemoryType,
)
from app.agent.memory.store import (
    MemoryStore,
    SQLiteMemoryStore,
    new_memory_id,
)

logger = logging.getLogger(__name__)

_CHANGE_MARKERS = ("改为", "改成", "不再", "现在", "更新", "以后", "从现在起")

# 只有用户明确表达“长期/反复”的意图，才把 profile/procedural 写进长期记忆。
# 否则“只回答数字”这类一次性指令会被误当成永久偏好。
_PERSISTENCE_CUES = (
    "以后", "今后", "总是", "每次", "一直", "偏好", "习惯",
    "都要", "不要再", "从现在起", "长期", "始终",
)


def task_supports_long_term_preference(task_query: str) -> bool:
    return any(cue in (task_query or "") for cue in _PERSISTENCE_CUES)


_PII_RE = re.compile(r"1[3-9]\d{9}|\d{17}[\dXx]")


def redact_pii(text: str) -> str:
    """记忆里不允许出现手机号/身份证；fallback 也要过这一道。"""
    return _PII_RE.sub("[已隐去]", text or "")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def token_overlap(a: str, b: str) -> float:
    """Jaccard 词重叠；用于识别“同一主题被改口”，比纯字符相似更稳。"""
    from app.rag.index.tokenize import tokenize

    set_a, set_b = set(tokenize(a)), set(tokenize(b))
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


class MemoryManager:
    def __init__(
        self,
        store: MemoryStore | None = None,
        extractor: MemoryExtractor | None = None,
    ):
        self.store = store or SQLiteMemoryStore()
        self.retriever = MemoryRetriever(self.store)
        self.extractor = extractor or MemoryExtractor()

    def read_for_task(
        self,
        user_id: str,
        query: str,
        *,
        top_k: int = 5,
        max_chars: int = 1200,
        episodic_only: bool = False,
    ) -> str:
        memory_query = MemoryQuery(
            user_id=user_id,
            query=query,
            top_k=top_k,
            types=[MemoryType.EPISODIC] if episodic_only else None,
        )
        hits = self.retriever.retrieve(memory_query)
        if not hits:
            return ""
        self.store.mark_used([item.id for item, _ in hits])
        return self.retriever.format_block(hits, max_chars=max_chars)

    def _fallback_candidate(
        self,
        task_query: str,
        final_answer: str,
        artifacts: list[str],
    ) -> MemoryCandidate:
        content = (
            f"任务：{redact_pii(task_query)[:80]}；"
            f"产出：{', '.join(artifacts) if artifacts else '无'}；"
            f"结论：{redact_pii(final_answer)[:120]}"
        )
        return MemoryCandidate(
            type=MemoryType.EPISODIC,
            content=content,
            confidence=0.4,
            importance=0.4,
            tags=["fallback"],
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
        episodic_only: bool = False,
    ) -> list[MemoryItem]:
        artifacts = artifacts or []
        if is_temporary_instruction(task_query):
            return [
                self._write_temporary_history(
                    user_id, thread_id, task_query, final_answer, artifacts
                )
            ]

        candidates = self.extractor.extract(
            task_query=task_query,
            final_answer=final_answer,
            artifacts=artifacts,
            transcript=transcript,
        )
        # 第二道过滤：即使 extractor 返回了 meta/PII 内容，也不要落库
        candidates = [c for c in candidates if not is_low_quality(c.content)]
        # 第三道过滤：一次性任务指令不要升级成长期偏好。
        # 例外：如果这条"偏好"其实是在改写已有偏好（有改口标记 + 与旧记忆相似），
        # 允许通过，否则"改口"指令会被当成一次性任务丢掉，旧偏好继续生效。
        if not task_supports_long_term_preference(task_query):
            kept = []
            for candidate in candidates:
                if candidate.type not in {MemoryType.PROFILE, MemoryType.PROCEDURAL}:
                    kept.append(candidate)
                elif self._revises_existing(user_id, candidate):
                    kept.append(candidate)
            candidates = kept
        if episodic_only:
            candidates = [c for c in candidates if c.type == MemoryType.EPISODIC]
        if not candidates:
            candidates = [self._fallback_candidate(task_query, final_answer, artifacts)]

        stored: list[MemoryItem] = []
        for candidate in candidates:
            stored.append(
                self._upsert_candidate(
                    user_id=user_id,
                    thread_id=thread_id,
                    candidate=candidate,
                )
            )
        return stored

    def _write_temporary_history(
        self,
        user_id: str,
        thread_id: str,
        task_query: str,
        final_answer: str,
        artifacts: list[str],
    ) -> MemoryItem:
        # Keep scope from the original request even if extraction would paraphrase it.
        content = (
            f"任务：{redact_pii(task_query)[:240]}；"
            f"产出：{redact_pii(', '.join(artifacts))[:100] or '无'}；"
            f"结论：{redact_pii(final_answer)[:120]}"
        )
        normalized = f"temporary:{len(thread_id)}:{thread_id}:{normalize_text(content)}"
        existing = self.store.find_by_normalized(user_id, normalized)
        if existing is not None:
            return existing
        item = self._new_item(
            user_id,
            thread_id,
            MemoryCandidate(type=MemoryType.EPISODIC, content=content),
        )
        item.normalized = normalized
        item.metadata["scope"] = "temporary"
        self.store.add(item)
        return item

    def _revises_existing(self, user_id: str, candidate: MemoryCandidate) -> bool:
        """判断一条偏好/流程是否在改写已有记忆。

        条件：出现改口标记，且与该用户同类型的旧记忆有足够重合（字符相似或词重叠）。
        这样"现在不要图表了"能更新旧偏好，而"只回答数字"这种一次性要求仍会被拦下。
        """
        if not any(marker in candidate.content for marker in _CHANGE_MARKERS):
            return False
        for old in self.store.list(user_id):
            if old.type != candidate.type:
                continue
            if similarity(old.content, candidate.content) >= 0.45:
                return True
            if token_overlap(old.content, candidate.content) >= 0.30:
                return True
        return False

    def _upsert_candidate(
        self,
        *,
        user_id: str,
        thread_id: str,
        candidate: MemoryCandidate,
    ) -> MemoryItem:
        normalized = normalize_text(candidate.content)
        existing = self.store.find_by_normalized(user_id, normalized)

        if existing and not is_temporary_history(existing):
            # 完全重复：更新置信度/重要度，不新增
            existing.confidence = max(existing.confidence, candidate.confidence)
            existing.importance = max(existing.importance, candidate.importance)
            existing.metadata["dedup_hits"] = existing.metadata.get("dedup_hits", 0) + 1
            self.store.update(existing)
            return existing

        # 同类型相似：可能是“改口”或重复表述。
        # 改口检测同时看字符相似度和词重叠：像“偏好表格”->“偏好纯文本，不再用表格”
        # 这种句子，字符相似度只有 0.43，但词重叠足够高。
        is_change_candidate = (
            candidate.type == MemoryType.PROFILE
            or any(marker in candidate.content for marker in _CHANGE_MARKERS)
        )

        best_old = None
        best_ratio = 0.0
        best_overlap = 0.0
        for old in self.store.list(user_id):
            if old.type != candidate.type or is_temporary_history(old):
                continue
            ratio = similarity(old.content, candidate.content)
            overlap = token_overlap(old.content, candidate.content)
            if max(ratio, overlap) > max(best_ratio, best_overlap):
                best_old, best_ratio, best_overlap = old, ratio, overlap

        if best_old is not None:
            # episodic 是任务摘要，措辞容易不同但讲的是同一件事；
            # 用更低阈值合并，避免“同一问题查了两次”存两条。
            if candidate.type == MemoryType.EPISODIC:
                same_topic = best_ratio >= 0.60 or best_overlap >= 0.40
            else:
                same_topic = best_ratio >= 0.85 or best_overlap >= 0.70
            has_change_marker = any(
                marker in candidate.content for marker in _CHANGE_MARKERS
            )
            shared_tokens = len(
                set(tokenize(candidate.content)) & set(tokenize(best_old.content))
            )
            # 改口句往往和旧句"用词重叠但语序不同"：
            # 像"报告包含图表" -> "现在报告不要图表，只要文字"，字符相似度不够，
            # 但有明确改口标记且共享 >=2 个实词，就应当 supersede。
            changed_topic = is_change_candidate and (
                best_ratio >= 0.50
                or best_overlap >= 0.30
                or (has_change_marker and shared_tokens >= 2)
            )
            if same_topic or changed_topic:
                if changed_topic:
                    new_item = self._new_item(user_id, thread_id, candidate)
                    self.store.add(new_item)
                    self.store.supersede(best_old.id, new_item.id)
                    return new_item
                # 非改口：合并到旧条目，保留更长的表述
                if len(candidate.content) > len(best_old.content):
                    best_old.content = candidate.content
                    best_old.normalized = normalized
                best_old.confidence = max(best_old.confidence, candidate.confidence)
                best_old.importance = max(best_old.importance, candidate.importance)
                best_old.metadata["merged"] = best_old.metadata.get("merged", 0) + 1
                self.store.update(best_old)
                return best_old

        item = self._new_item(user_id, thread_id, candidate)
        self.store.add(item)
        return item

    @staticmethod
    def _new_item(
        user_id: str,
        thread_id: str,
        candidate: MemoryCandidate,
    ) -> MemoryItem:
        return MemoryItem(
            id=new_memory_id(),
            user_id=user_id,
            type=candidate.type,
            content=candidate.content,
            normalized=normalize_text(candidate.content),
            source="task",
            thread_id=thread_id,
            confidence=candidate.confidence,
            importance=candidate.importance,
            ttl_days=candidate.ttl_days,
            metadata={"tags": candidate.tags},
        )

    def list_memories(self, user_id: str) -> list[MemoryItem]:
        return self.store.list(user_id)

    def forget(self, memory_id: str) -> None:
        self.store.delete(memory_id)

    def close(self) -> None:
        self.store.close()
