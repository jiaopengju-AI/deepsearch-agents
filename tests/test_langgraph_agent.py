"""LangGraph 主图 / 子图的离线测试（不调用真实模型）。"""

from __future__ import annotations

import os

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

os.environ.setdefault("CONTEXT_STRATEGY", "v1")

from app.agent.graph.subagents import build_subagent  # noqa: E402
from app.agent.graph.supervisor import build_supervisor_graph  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.prompts.registry import PromptSet  # noqa: E402


def _fake(messages):
    return GenericFakeChatModel(messages=iter(messages))


def _task_call(subagent: str, desc: str = "查一下 X", call_id: str = "call_1"):
    return {
        "name": "task",
        "args": {"subagent_type": subagent, "description": desc},
        "id": call_id,
        "type": "tool_call",
    }


@pytest.fixture(autouse=True)
def _v1_context(monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("CONTEXT_STRATEGY", "v1")
    yield
    get_settings.cache_clear()


def _build(sub_messages, sup_messages, sub_name="网络搜索助手"):
    prompt_set = PromptSet(
        version="v2", main_system_prompt="你是主管。", sub_agents={}
    )
    sub = build_subagent(
        name=sub_name,
        description="测试用",
        system_prompt="你是专家。",
        tools=[],
        model=_fake(sub_messages),
    )
    graph = build_supervisor_graph(
        prompt_set=prompt_set,
        subagents={sub_name: sub},
        tools=[],
        model=_fake(sup_messages),
        checkpointer=None,
    )
    return graph


async def test_supervisor_dispatches_task_and_returns_final_answer():
    graph = _build(
        sub_messages=[AIMessage(content="子智能体结论：X=42")],
        sup_messages=[
            AIMessage(content="", tool_calls=[_task_call("网络搜索助手")]),
            AIMessage(content="最终答案：X 是 42"),
        ],
    )
    result = await graph.ainvoke({"messages": [HumanMessage(content="帮我查 X")]})
    messages = result["messages"]

    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "X=42" in tool_msgs[0].content
    assert tool_msgs[0].tool_call_id == "call_1"
    assert messages[-1].content == "最终答案：X 是 42"


async def test_unknown_subagent_returns_structured_error():
    graph = _build(
        sub_messages=[AIMessage(content="不会用到")],
        sup_messages=[
            AIMessage(content="", tool_calls=[_task_call("不存在的专家")]),
            AIMessage(content="好的，我换个方式"),
        ],
    )
    result = await graph.ainvoke({"messages": [HumanMessage(content="hi")]})
    tool_msg = [m for m in result["messages"] if isinstance(m, ToolMessage)][0]
    assert "UNKNOWN_SUBAGENT" in tool_msg.content


async def test_two_task_calls_run_concurrently_and_keep_order():
    prompt_set = PromptSet(version="v2", main_system_prompt="x", sub_agents={})
    subs = {
        "A": build_subagent(
            name="A", description="", system_prompt="", tools=[],
            model=_fake([AIMessage(content="来自 A")]),
        ),
        "B": build_subagent(
            name="B", description="", system_prompt="", tools=[],
            model=_fake([AIMessage(content="来自 B")]),
        ),
    }
    graph = build_supervisor_graph(
        prompt_set=prompt_set,
        subagents=subs,
        tools=[],
        model=_fake([
            AIMessage(
                content="",
                tool_calls=[
                    _task_call("A", "任务A", "call_a"),
                    _task_call("B", "任务B", "call_b"),
                ],
            ),
            AIMessage(content="都完成了"),
        ]),
    )
    result = await graph.ainvoke({"messages": [HumanMessage(content="并行")]})
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["call_a", "call_b"]
    assert tool_msgs[0].content == "来自 A"
    assert tool_msgs[1].content == "来自 B"
