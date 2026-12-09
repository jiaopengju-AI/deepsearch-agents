"""Token 估算。

LangChain 的 `count_tokens_approximately` 对中英文都可用，且不依赖 tiktoken
的具体编码；这里包一层，方便以后替换成精确计数。
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage
from langchain_core.messages.utils import count_tokens_approximately


def count_message_tokens(messages: list[BaseMessage]) -> int:
    if not messages:
        return 0
    return int(count_tokens_approximately(messages))


def count_text_tokens(text: str) -> int:
    from langchain_core.messages import HumanMessage

    return count_message_tokens([HumanMessage(content=text)])
