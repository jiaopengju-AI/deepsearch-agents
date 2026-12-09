"""LangGraph 原生 Agent 图。

- `state`：共享状态定义（messages + add_messages reducer）
- `subagents`：子智能体子图（自己的 model ↔ tools 循环）
- `supervisor`：主图（supervisor ↔ tools，task 调用由 tools 节点分派给子图）

与旧 DeepAgents 实现的对照见 docs/learn/02、03 章。
"""

from app.agent.graph.state import AgentState
from app.agent.graph.subagents import build_subagent, run_subagent
from app.agent.graph.supervisor import build_supervisor_graph

__all__ = [
    "AgentState",
    "build_subagent",
    "run_subagent",
    "build_supervisor_graph",
]
