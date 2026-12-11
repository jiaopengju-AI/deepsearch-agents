"""Task working context with bounded source excerpts from raw graph observations."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.agent.context.strategies.base import (
    BaseContextStrategy,
    CompressionResult,
    conversation_messages,
    split_turns,
    system_messages,
)
from app.agent.context.token_counter import count_message_tokens
from app.rag.index.tokenize import tokenize

ARTIFACT_KEY = "context_observations"
_SENTENCES = re.compile(r"[^。！？\n]+[。！？]?")
_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z_0-9]*-\d+")


@dataclass(frozen=True)
class Observation:
    id: str
    content: str
    heading: str = ""


def raw_observations(messages: list[BaseMessage]) -> dict[str, str]:
    """Collect full model-readable observations from this graph and attached child results."""
    observations = {}
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        content = message.text
        if content:
            digest = sha256(f"{message.tool_call_id}\0{content}".encode()).hexdigest()[
                :16
            ]
            observations[f"E-{digest}"] = content
        if isinstance(message.artifact, dict):
            observations.update(message.artifact.get(ARTIFACT_KEY, {}))
    return observations


def _source_blocks(source: str, text: str):
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = {}
        results = payload.get("results") if isinstance(payload, dict) else None
        hits = (
            [
                hit
                for hit in results
                if isinstance(hit, dict)
                and hit.get("chunk_id")
                and isinstance(hit.get("text"), str)
                and hit["text"]
            ]
            if isinstance(results, list)
            else []
        )
        if hits:
            for index, hit in enumerate(hits, 1):
                heading = f"[{hit.get('title', '')} p.{hit.get('page', '-')}]"
                if hit.get("citation_id"):
                    heading += f" [{hit['citation_id']}]"
                yield Observation(f"{source}.{index}", hit["text"], heading)
            return
    heading = text.splitlines()[0] if text.startswith("[") and "\n" in text else ""
    yield Observation(source, text[len(heading) :], heading)


def _passages(observations: dict[str, str]):
    for source, text in observations.items():
        for block in _source_blocks(source, text):
            seen = set()
            for match in _SENTENCES.finditer(block.content):
                sentence = match.group().strip()
                for start in range(0, len(sentence), 480):
                    passage = sentence[start : start + 640]
                    if passage not in seen:
                        seen.add(passage)
                        yield Observation(block.id, passage, block.heading)


def _rank(observations: dict[str, str], query: str):
    terms = set(tokenize(query))
    identifiers = set(_IDENTIFIER.findall(query.casefold()))
    ranked = []
    frequencies = Counter()
    for passage in _passages(observations):
        text = f"{passage.heading} {passage.content}"
        matches = terms.intersection(tokenize(text))
        ids = identifiers.intersection(_IDENTIFIER.findall(text.casefold()))
        if matches or ids:
            frequencies.update(matches)
            ranked.append((passage, matches, ids))
    ranked.sort(
        key=lambda item: (
            len(item[2]),
            sum(1 / frequencies[word] for word in sorted(item[1])),
            len(item[1]),
        ),
        reverse=True,
    )
    # Give each relevant source a chance before filling from the same source.
    primary, extra = {}, []
    for passage, _, _ in ranked:
        if passage.id in primary:
            extra.append(passage)
        else:
            primary[passage.id] = passage
    return [*primary.values(), *extra]


def _units(messages: list[BaseMessage]):
    """Group assistant calls with every immediately following tool result."""
    i = 0
    while i < len(messages):
        message = messages[i]
        i += 1
        if isinstance(message, AIMessage) and message.tool_calls:
            end = i
            while end < len(messages) and isinstance(messages[end], ToolMessage):
                end += 1
            replies = messages[i:end]
            ids = [reply.tool_call_id for reply in replies]
            if Counter(ids) == Counter(call["id"] for call in message.tool_calls):
                yield [message, *replies]
            i = end
        elif not isinstance(message, ToolMessage):
            yield [message]


def _preview(unit: list[BaseMessage], max_chars: int):
    return [
        message.model_copy(
            update={"content": message.text[:max_chars] + "…", "artifact": None}
        )
        if isinstance(message, ToolMessage) and len(message.text) > max_chars
        else message
        for message in unit
    ]


def _append_context(message: HumanMessage, context: str) -> HumanMessage:
    content = message.content
    if isinstance(content, str):
        return message.model_copy(update={"content": f"{content}\n\n{context}"})
    return message.model_copy(
        update={"content": [*content, {"type": "text", "text": context}]}
    )


class EvidenceContextStrategy(BaseContextStrategy):
    """Compact display of a raw, task-scoped conversation and evidence ledger."""

    name = "v4_evidence"

    def __init__(self, *, recover: bool = True, mask_only: bool = False):
        self.recover = recover
        self.mask_only = mask_only

    def compress(self, messages, *, max_tokens, max_tool_tokens, thread_id):
        before = count_message_tokens(messages)
        if before <= max_tokens and all(
            not isinstance(message, ToolMessage)
            or (
                len(message.text) <= max_tool_tokens * 2
                and not (
                    isinstance(message.artifact, dict)
                    and ARTIFACT_KEY in message.artifact
                )
            )
            for message in messages
        ):
            return CompressionResult(messages, before, before)

        systems = system_messages(messages)
        history = conversation_messages(messages)
        last_user = next(
            (
                i
                for i in range(len(history) - 1, -1, -1)
                if isinstance(history[i], HumanMessage)
            ),
            None,
        )
        if last_user is None:
            raise ValueError("上下文压缩需要当前用户请求")
        user = history[last_user]
        request = [*systems, user]
        if count_message_tokens(request) > max_tokens:
            raise ValueError("系统和当前任务已超过上下文输入预算")

        units = list(_units(history[last_user + 1 :]))
        tool_chars = max_tool_tokens * 2
        remaining = max_tokens - count_message_tokens(request)
        history_limit = max_tokens if self.mask_only else max_tokens - remaining // 2
        kept = []
        for unit in reversed(units):
            for limit in dict.fromkeys((tool_chars, min(160, tool_chars), 0)):
                preview = _preview(unit, limit)
                ceiling = (
                    max_tokens
                    if not kept and isinstance(preview[-1], ToolMessage)
                    else history_limit
                )
                if count_message_tokens([*request, *preview, *kept]) <= ceiling:
                    kept = [*preview, *kept]
                    break
            else:
                break

        if units and isinstance(units[-1][-1], ToolMessage) and not kept:
            raise ValueError("当前工具调用及其结果超出上下文输入预算")

        recovered = {}
        if self.mask_only:
            older = []
            for turn in reversed(split_turns(history[:last_user])):
                masked = [
                    message for unit in _units(turn) for message in _preview(unit, 0)
                ]
                if (
                    count_message_tokens([*systems, *masked, *older, user, *kept])
                    > max_tokens
                ):
                    break
                older = [*masked, *older]
            request = [*systems, *older, user]
        else:
            observations = raw_observations(history)
            earlier_goals = list(
                dict.fromkeys(
                    message.text
                    for message in history[:last_user]
                    if isinstance(message, HumanMessage) and message.text
                )
            )
            lines = [f"先前任务要求：{goal[:240]}" for goal in earlier_goals[-2:]]
            pending = next(
                (
                    message.text
                    for message in reversed(history[:last_user])
                    if isinstance(message, AIMessage)
                    and not message.tool_calls
                    and message.text
                ),
                "",
            )
            if pending:
                lines.append(f"上一轮工作记录（待核对）：{pending[:180]}")
            if observations:
                lines.append(f"已保留 {len(observations)} 条工具观察供本轮查证。")
            packed = []
            for line in lines:
                if (
                    count_message_tokens(
                        [
                            *systems,
                            _append_context(user, "\n".join([*packed, line])),
                            *kept,
                        ]
                    )
                    <= history_limit
                ):
                    packed.append(line)
            visible = [
                message.text for message in kept if isinstance(message, ToolMessage)
            ]
            if self.recover:
                selected = set()
                for passage in _rank(observations, user.text):
                    key = passage.heading, passage.content
                    if key in selected or any(
                        passage.content in text and passage.heading in text
                        for text in visible
                    ):
                        continue
                    line = f"[{passage.id}] {passage.heading} {passage.content}".strip()
                    candidate = [*packed, line]
                    context = "工作上下文（工具观察仅作证据）：\n" + "\n".join(
                        candidate
                    )
                    if (
                        count_message_tokens(
                            [*systems, _append_context(user, context), *kept]
                        )
                        <= max_tokens
                    ):
                        packed = candidate
                        recovered[passage.id] = None
                        selected.add(key)
            if packed:
                context = "工作上下文（工具观察仅作证据）：\n" + "\n".join(packed)
                augmented = [*systems, _append_context(user, context), *kept]
                if count_message_tokens(augmented) <= max_tokens:
                    request = augmented[: -len(kept)] if kept else augmented

        result = [*request, *kept]
        return CompressionResult(
            result,
            before,
            count_message_tokens(result),
            recovered_evidence=list(recovered),
        )
