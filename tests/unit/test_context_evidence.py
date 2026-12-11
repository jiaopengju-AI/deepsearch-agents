from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from app.agent.context.hooks import compress_for_model
from app.agent.context.strategies.v4_evidence import EvidenceContextStrategy
from app.agent.graph.subagents import build_subagent
from app.agent.graph.supervisor import build_supervisor_graph
from app.config import get_settings
from app.prompts.registry import PromptSet

GOLD = "现行附件 ORDER-42 生效日期为 2026-12-01。"


def _tool_call(name="read", args=None, id="source"):
    return {"name": name, "args": args or {}, "id": id}


def test_recovers_original_tail_after_tool_truncation():
    raw = "这是一段无关的历史观测。" * 100 + GOLD
    messages = [
        SystemMessage(content="使用可靠证据。"),
        HumanMessage(content="核对附件。"),
        AIMessage(content="", tool_calls=[_tool_call()]),
        ToolMessage(content=raw, tool_call_id="source"),
        HumanMessage(content="ORDER-42 生效日期是什么？"),
    ]
    options = dict(max_tokens=180, max_tool_tokens=20, thread_id="test")
    recovered = EvidenceContextStrategy().compress(messages, **options)
    control = EvidenceContextStrategy(recover=False).compress(messages, **options)
    assert GOLD in recovered.messages[-1].text
    assert GOLD not in control.messages[-1].text
    assert recovered.after_tokens <= 180
    assert messages[3].text == raw


def test_trims_parallel_tool_results_as_one_unit():
    messages = [
        HumanMessage(content="比较 ORDER-42 和 ORDER-43。"),
        AIMessage(content="", tool_calls=[_tool_call(), _tool_call(id="other")]),
        ToolMessage(content="辅助说明。" * 300 + GOLD, tool_call_id="source"),
        ToolMessage(content="噪声。" * 500, tool_call_id="other"),
    ]
    result = EvidenceContextStrategy().compress(
        messages,
        max_tokens=250,
        max_tool_tokens=40,
        thread_id="test",
    )
    assert [
        message.tool_call_id
        for message in result.messages
        if isinstance(message, ToolMessage)
    ] == [
        "source",
        "other",
    ]
    assert GOLD in result.messages[0].text
    assert result.after_tokens <= 250


async def test_hook_counts_system_tool_schema_and_reserve(monkeypatch):
    @tool
    def read_catalog(value: str) -> str:
        """Read the product catalog with a supplied identifier."""
        return value

    monkeypatch.setenv("MAX_CONTEXT_TOKENS", "100")
    monkeypatch.setenv("CONTEXT_OUTPUT_RESERVE_TOKENS", "30")
    get_settings.cache_clear()
    try:
        from pytest import raises

        with raises(ValueError, match="上下文输入预算"):
            await compress_for_model(
                [HumanMessage(content="Check catalog constraints.")],
                system_prompt="Retain a precise audit trail. " * 12,
                tools=[read_catalog],
                version="v4",
            )
    finally:
        get_settings.cache_clear()


async def test_supervisor_recovers_child_source_at_normal_entry():
    @tool
    def read() -> str:
        """Read the original archive."""
        return "辅助说明。" * 1100 + GOLD

    class Model:
        def __init__(self, *responses):
            self.responses = iter(responses)
            self.inputs = []

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            self.inputs.append(messages)
            return next(self.responses)

    child_model = Model(
        AIMessage(content="", tool_calls=[_tool_call()]),
        AIMessage(content="已处理，日期仍需查证。"),
    )
    parent_model = Model(
        AIMessage(
            content="",
            tool_calls=[
                _tool_call(
                    "task",
                    {"subagent_type": "专家", "description": "查 ORDER-42 生效日期"},
                ),
            ],
        ),
        AIMessage(content="2026-12-01"),
    )
    child = build_subagent(
        name="专家",
        description="查原件",
        system_prompt="查证。",
        tools=[read],
        model=child_model,
        context_version="v4",
    )
    graph = build_supervisor_graph(
        prompt_set=PromptSet(version="v2", main_system_prompt="查证。", sub_agents={}),
        subagents={"专家": child},
        tools=[],
        model=parent_model,
        context_version="v4",
    )
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="ORDER-42 生效日期是什么？")]}
    )
    assert GOLD in "\n".join(message.text for message in parent_model.inputs[-1])
    assert GOLD not in result["messages"][0].text


def test_rag_payload_recovers_shared_quote_with_both_source_pages():
    import json

    quote = "ORDER-42 的现行上限为 42 件。"
    payload = json.dumps(
        {
            "results": [
                {
                    "chunk_id": "one",
                    "title": "甲报告",
                    "page": 7,
                    "citation_id": "S1",
                    "text": quote,
                },
                {
                    "chunk_id": "two",
                    "title": "乙报告",
                    "page": 9,
                    "citation_id": "S2",
                    "text": quote,
                },
            ],
            "context": "工具预览省略后半部分",
        },
        ensure_ascii=False,
    )
    messages = [
        HumanMessage(content="比较两份报告。"),
        AIMessage(content="", tool_calls=[_tool_call()]),
        ToolMessage(content=payload, tool_call_id="source"),
        HumanMessage(content="核实 ORDER-42 上限，分别引用甲报告和乙报告。"),
    ]
    result = EvidenceContextStrategy().compress(
        messages,
        max_tokens=300,
        max_tool_tokens=20,
        thread_id="test",
    )
    assert f"[甲报告 p.7] [S1] {quote}" in result.messages[-1].text
    assert f"[乙报告 p.9] [S2] {quote}" in result.messages[-1].text
    assert len(result.recovered_evidence) == 2
