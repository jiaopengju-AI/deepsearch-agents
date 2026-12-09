"""HITL 审批 + 子智能体续跑的离线测试。"""

from __future__ import annotations

import os

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

os.environ.setdefault("CONTEXT_STRATEGY", "v1")

from app.agent.graph.subagents import build_subagent, run_subagent  # noqa: E402
from app.agent.graph.supervisor import build_supervisor_graph  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.prompts.registry import PromptSet  # noqa: E402

CALLED: list[str] = []


@tool("generate_markdown")
def generate_markdown(content: str, filename: str) -> str:
    """写文件（测试用，记录调用次数）。"""
    CALLED.append(filename)
    return f"已写入 {filename}"


def _fake(messages):
    return GenericFakeChatModel(messages=iter(messages))


def _write_call(call_id: str = "call_w"):
    return {
        "name": "generate_markdown",
        "args": {"content": "# hi", "filename": "note.md"},
        "id": call_id,
        "type": "tool_call",
    }


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    CALLED.clear()
    get_settings.cache_clear()
    monkeypatch.setenv("CONTEXT_STRATEGY", "v1")
    monkeypatch.setenv("ENABLE_HITL", "true")
    monkeypatch.setenv("APPROVAL_REQUIRED_TOOLS", "generate_markdown")
    yield
    get_settings.cache_clear()


def _build_hitl_graph():
    prompt_set = PromptSet(version="v2", main_system_prompt="你是主管。", sub_agents={})
    return build_supervisor_graph(
        prompt_set=prompt_set,
        subagents={},
        tools=[generate_markdown],
        model=_fake([
            AIMessage(content="", tool_calls=[_write_call()]),
            AIMessage(content="都做完了"),
        ]),
        checkpointer=InMemorySaver(),
        name="hitl-test",
    )


async def test_hitl_pauses_then_executes_on_approval():
    graph = _build_hitl_graph()
    config = {"configurable": {"thread_id": "t-approve"}}

    first = await graph.ainvoke({"messages": [HumanMessage(content="写个文件")]}, config=config)
    assert "__interrupt__" in first
    payload = first["__interrupt__"][0].value
    assert payload["calls"][0]["name"] == "generate_markdown"
    assert CALLED == []  # 挂起时绝不能有副作用

    second = await graph.ainvoke(
        Command(resume={"decisions": {"call_w": {"approved": True, "reason": "ok"}}}),
        config=config,
    )
    assert CALLED == ["note.md"]
    tool_msgs = [m for m in second["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs and "已写入" in tool_msgs[0].content
    assert second["messages"][-1].content == "都做完了"


async def test_hitl_rejection_blocks_tool():
    graph = _build_hitl_graph()
    config = {"configurable": {"thread_id": "t-reject"}}

    await graph.ainvoke({"messages": [HumanMessage(content="写个文件")]}, config=config)
    result = await graph.ainvoke(
        Command(resume={"approved": False, "reason": "不要写盘"}),
        config=config,
    )
    assert CALLED == []
    tool_msg = [m for m in result["messages"] if isinstance(m, ToolMessage)][0]
    assert "APPROVAL_REJECTED" in tool_msg.content


class FlakyModel:
    """第一次调用抛错，第二次返回结果，用来验证子图续跑。"""

    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, config=None, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("model temporarily unavailable")
        return AIMessage(content="续跑成功：结论是 42")


async def test_subagent_resumes_from_checkpoint_without_replay():
    model = FlakyModel()
    sub = build_subagent(
        name="测试专家",
        description="",
        system_prompt="你是专家。",
        tools=[],
        model=model,
        checkpointer=InMemorySaver(),
    )
    text = await run_subagent(
        sub, "查一下 X", thread_id="sess:sub:call_1", max_attempts=2
    )
    assert "42" in text
    assert model.calls == 2

    state = await sub.aget_state({"configurable": {"thread_id": "sess:sub:call_1"}})
    human = [m for m in state.values["messages"] if isinstance(m, HumanMessage)]
    assert len(human) == 1, "续跑不应该重复追加用户消息"
