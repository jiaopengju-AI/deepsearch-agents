"""Explicit temporary instructions and historical recall."""

import re

from app.agent.memory.schemas import MemoryItem, MemoryType

_TEMPORARY = re.compile(
    r"仅(?:限)?(?:本次|这一次|这次|本轮|这一轮)|只在(?:本次|这一次|这次|本轮|这一轮)"
    r"|(?:本次|这一次|这次|本轮|这一轮)[^。！？；\n]{0,32}"
    r"(?:先|只|改为|改成|使用|采用|用)"
    r"|(?:暂时|临时)(?:改为|改成|采用|使用|用)"
)
_HISTORY = re.compile(
    r"上(?:一)?次|上(?:一)?轮|上回|前一次|之前那次|过去一次|此前|历史记录"
    r"|^\s*回顾|(?:请|帮我|给我)回顾"
)
_LEGACY_TASK = re.compile(r"^任务[：:]\s*(?P<task>.*?)(?:[；;]\s*产出[：:]|$)", re.DOTALL)


def is_temporary_instruction(text: str) -> bool:
    return bool(_TEMPORARY.search(text))


def requests_history(text: str) -> bool:
    return bool(_HISTORY.search(text))


def is_temporary_history(item: MemoryItem) -> bool:
    if item.type != MemoryType.EPISODIC:
        return False
    if item.metadata.get("scope") == "temporary":
        return True
    # Older fallback summaries still carry the original task prefix.
    legacy = _LEGACY_TASK.match(item.content)
    return legacy is not None and is_temporary_instruction(legacy["task"])
