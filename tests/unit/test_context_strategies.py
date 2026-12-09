from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent.context.strategies.v1_truncate import TruncateStrategy
from app.agent.context.strategies.v2_llm_summarize import LLMSummarizeStrategy
from app.agent.context.strategies.v3_hierarchical import HierarchicalStrategy


def _messages():
    messages = [SystemMessage(content="system")]
    for i in range(6):
        messages.append(HumanMessage(content=f"turn {i}"))
        messages.append(AIMessage(content=f"call {i}"))
        messages.append(
            ToolMessage(content="x" * 3000 + f" fact {i}", tool_call_id=f"c{i}", name="tool")
        )
        messages.append(AIMessage(content=f"answer {i}"))
    messages.append(HumanMessage(content="总结"))
    return messages


def test_v1_truncates_tools_and_drops_old_turns():
    result = TruncateStrategy(keep_turns=2).compress(
        _messages(), max_tokens=1000, max_tool_tokens=100, thread_id="t"
    )
    assert result.after_tokens < result.before_tokens
    assert result.truncated_tools > 0
    assert result.dropped_turns > 0


def test_v2_uses_summary(monkeypatch):
    strategy = LLMSummarizeStrategy(keep_turns=2)
    monkeypatch.setattr(strategy, "_summarize", lambda turns: "摘要：fact 0，来源 S1")
    result = strategy.compress(
        _messages(), max_tokens=1000, max_tool_tokens=100, thread_id="t"
    )
    assert result.summary_used is True
    text = "\n".join(str(m.content) for m in result.messages)
    assert "摘要：fact 0，来源 S1" in text


def test_v3_uses_structured_context(monkeypatch):
    strategy = HierarchicalStrategy(keep_turns=2)
    monkeypatch.setattr(
        strategy,
        "_extract",
        lambda turns, thread_id: ('{"facts":[{"fact":"fact 0","source":"S1"}]}', "data/context/fake.txt"),
    )
    result = strategy.compress(
        _messages(), max_tokens=1000, max_tool_tokens=100, thread_id="t"
    )
    assert result.summary_used is True
    text = "\n".join(str(m.content) for m in result.messages)
    assert "<structured_context>" in text
    assert "data/context/fake.txt" in text
