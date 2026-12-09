"""
上下文预算中间件。

它挂在 DeepAgents 的 `wrap_model_call` 上：每次模型调用前，把消息列表
按当前策略压缩，再交给模型。这样不用改 Agent 主循环，也不影响工具调用。

注意：DeepAgents 0.5.7 自带 `SummarizationMiddleware`，它在我们的中间件之前
运行。所以这里是“第二层治理”：
- 自带摘要负责长对话兜底；
- 我们的策略负责工具输出截断、结构化证据、可配置的预算。
面试时要讲清楚这两层的关系，不要说成“从零实现”。
"""

from __future__ import annotations

import logging

from langchain.agents.middleware import AgentMiddleware

from app.agent.context.strategies.base import ContextStrategy
from app.api.context import get_thread_context

logger = logging.getLogger(__name__)


class ContextBudgetMiddleware(AgentMiddleware):
    name = "ContextBudgetMiddleware"

    def __init__(
        self,
        strategy: ContextStrategy,
        *,
        max_tokens: int,
        max_tool_tokens: int,
    ):
        super().__init__()
        self.strategy = strategy
        self.max_tokens = max_tokens
        self.max_tool_tokens = max_tool_tokens

    def wrap_model_call(self, request, handler):
        thread_id = get_thread_context() or "default"
        result = self.strategy.compress(
            request.messages,
            max_tokens=self.max_tokens,
            max_tool_tokens=self.max_tool_tokens,
            thread_id=thread_id,
        )
        self._log(result)
        return handler(request.override(messages=result.messages))

    async def awrap_model_call(self, request, handler):
        thread_id = get_thread_context() or "default"
        result = await self.strategy.acompress(
            request.messages,
            max_tokens=self.max_tokens,
            max_tool_tokens=self.max_tool_tokens,
            thread_id=thread_id,
        )
        self._log(result)
        return await handler(request.override(messages=result.messages))

    def _log(self, result) -> None:
        logger.info(
            "context[%s] tokens %d -> %d, dropped_turns=%d, truncated_tools=%d, summary=%s",
            self.strategy.name,
            result.before_tokens,
            result.after_tokens,
            result.dropped_turns,
            result.truncated_tools,
            result.summary_used,
        )
