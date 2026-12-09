"""Agent 行为评测（离线，不调用真实模型）。

覆盖的是"编排层"正确性，而不是回答质量：

1. 路由：task 调用有没有落到正确的子图，结果有没有回到父图；
2. 并行：同一轮多个 task 是否都执行、顺序是否与 tool_calls 一致；
3. HITL：挂起时有没有副作用、批准后是否执行、拒绝后是否被拦住；
4. 恢复：子图失败后能否用同一 thread_id 续跑且不重复追加消息。

用法：
    uv run python -m evals.runners.run_agent

产物：
    evals/results/agent_offline_<timestamp>.json
    evals/reports/agent_offline.md
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CONTEXT_STRATEGY", "v1")
os.environ.setdefault("MEMORY_STRATEGY", "v1")
os.environ.setdefault("ENABLE_HITL", "true")
os.environ.setdefault("APPROVAL_REQUIRED_TOOLS", "generate_markdown")

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from app.agent.graph.subagents import build_subagent, run_subagent  # noqa: E402
from app.agent.graph.supervisor import build_supervisor_graph  # noqa: E402
from app.config import PROJECT_ROOT, get_settings  # noqa: E402
from app.prompts.registry import PromptSet  # noqa: E402
from evals.metrics.agent import summarize  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
REPORTS_DIR = PROJECT_ROOT / "evals" / "reports"

PROMPT_SET = PromptSet(version="eval", main_system_prompt="你是主管。", sub_agents={})
WRITTEN: list[str] = []


@tool("generate_markdown")
def generate_markdown(content: str, filename: str) -> str:
    """写文件（评测用替身，只记录调用）。"""
    WRITTEN.append(filename)
    return f"已写入 {filename}"


def fake(messages):
    return GenericFakeChatModel(messages=iter(messages))


def task_call(subagent: str, description: str, call_id: str) -> dict:
    return {
        "name": "task",
        "args": {"subagent_type": subagent, "description": description},
        "id": call_id,
        "type": "tool_call",
    }


def write_call(call_id: str = "call_w") -> dict:
    return {
        "name": "generate_markdown",
        "args": {"content": "# hi", "filename": "note.md"},
        "id": call_id,
        "type": "tool_call",
    }


def make_sub(name: str, text: str, *, checkpointer=None):
    return build_subagent(
        name=name,
        description="",
        system_prompt="你是专家。",
        tools=[],
        model=fake([AIMessage(content=text)]),
        checkpointer=checkpointer,
    )


def make_supervisor(sup_messages, subagents=None, tools=None, checkpointer=None):
    return build_supervisor_graph(
        prompt_set=PROMPT_SET,
        subagents=subagents or {},
        tools=tools or [],
        model=fake(sup_messages),
        checkpointer=checkpointer or InMemorySaver(),
        name="eval-supervisor",
    )


# ---------------------------------------------------------------- cases


async def case_dispatch() -> tuple[bool, str]:
    sub = make_sub("网络搜索助手", "子智能体结论：X=42")
    graph = make_supervisor(
        [
            AIMessage(content="", tool_calls=[task_call("网络搜索助手", "查 X", "call_1")]),
            AIMessage(content="最终答案：42"),
        ],
        {"网络搜索助手": sub},
    )
    res = await graph.ainvoke(
        {"messages": [HumanMessage(content="查 X")]},
        config={"configurable": {"thread_id": "eval-dispatch"}},
    )
    tool_msgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
    ok = (
        len(tool_msgs) == 1
        and "X=42" in tool_msgs[0].content
        and tool_msgs[0].tool_call_id == "call_1"
        and res["messages"][-1].content == "最终答案：42"
    )
    return ok, f"tool_msgs={len(tool_msgs)}"


async def case_unknown_subagent() -> tuple[bool, str]:
    sub = make_sub("网络搜索助手", "不会用到")
    graph = make_supervisor(
        [
            AIMessage(content="", tool_calls=[task_call("不存在的专家", "x", "call_x")]),
            AIMessage(content="我换个方式"),
        ],
        {"网络搜索助手": sub},
    )
    res = await graph.ainvoke(
        {"messages": [HumanMessage(content="hi")]},
        config={"configurable": {"thread_id": "eval-unknown"}},
    )
    tool_msg = [m for m in res["messages"] if isinstance(m, ToolMessage)][0]
    return "UNKNOWN_SUBAGENT" in tool_msg.content, tool_msg.content[:80]


async def case_parallel_dispatch() -> tuple[bool, str]:
    subs = {
        "A": make_sub("A", "来自 A"),
        "B": make_sub("B", "来自 B"),
    }
    graph = make_supervisor(
        [
            AIMessage(
                content="",
                tool_calls=[
                    task_call("A", "任务 A", "call_a"),
                    task_call("B", "任务 B", "call_b"),
                ],
            ),
            AIMessage(content="都完成"),
        ],
        subs,
    )
    res = await graph.ainvoke(
        {"messages": [HumanMessage(content="并行")]},
        config={"configurable": {"thread_id": "eval-parallel"}},
    )
    msgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
    ok = (
        [m.tool_call_id for m in msgs] == ["call_a", "call_b"]
        and msgs[0].content == "来自 A"
        and msgs[1].content == "来自 B"
    )
    return ok, f"ids={[m.tool_call_id for m in msgs]}"


async def case_hitl_approve() -> tuple[bool, str]:
    WRITTEN.clear()
    graph = make_supervisor(
        [
            AIMessage(content="", tool_calls=[write_call()]),
            AIMessage(content="写完了"),
        ],
        tools=[generate_markdown],
    )
    config = {"configurable": {"thread_id": "eval-approve"}}
    first = await graph.ainvoke({"messages": [HumanMessage(content="写文件")]}, config=config)
    if "__interrupt__" not in first:
        return False, "没有触发 interrupt"
    if WRITTEN:
        return False, "挂起阶段产生了副作用"
    second = await graph.ainvoke(
        Command(resume={"decisions": {"call_w": {"approved": True, "reason": "ok"}}}),
        config=config,
    )
    return (
        WRITTEN == ["note.md"] and second["messages"][-1].content == "写完了",
        f"written={WRITTEN}",
    )


async def case_hitl_reject() -> tuple[bool, str]:
    WRITTEN.clear()
    graph = make_supervisor(
        [
            AIMessage(content="", tool_calls=[write_call()]),
            AIMessage(content="好的，不写"),
        ],
        tools=[generate_markdown],
    )
    config = {"configurable": {"thread_id": "eval-reject"}}
    await graph.ainvoke({"messages": [HumanMessage(content="写文件")]}, config=config)
    res = await graph.ainvoke(
        Command(resume={"approved": False, "reason": "不允许写盘"}),
        config=config,
    )
    tool_msg = [m for m in res["messages"] if isinstance(m, ToolMessage)][0]
    return (
        WRITTEN == [] and "APPROVAL_REJECTED" in tool_msg.content,
        f"written={WRITTEN}",
    )


class FlakyModel:
    def __init__(self) -> None:
        self.calls = 0

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, config=None, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("model temporarily unavailable")
        return AIMessage(content="续跑成功：X=42")


async def case_subagent_recovery() -> tuple[bool, str]:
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
        sub, "查 X", thread_id="eval:sub:call_1", max_attempts=2
    )
    state = await sub.aget_state({"configurable": {"thread_id": "eval:sub:call_1"}})
    human = [m for m in state.values.get("messages", []) if isinstance(m, HumanMessage)]
    ok = "42" in text and model.calls == 2 and len(human) == 1
    return ok, f"calls={model.calls} human={len(human)}"


CASES = [
    ("dispatch_task", ["routing"], case_dispatch),
    ("unknown_subagent", ["routing"], case_unknown_subagent),
    ("parallel_dispatch", ["parallel"], case_parallel_dispatch),
    ("hitl_approve", ["approval"], case_hitl_approve),
    ("hitl_reject", ["approval"], case_hitl_reject),
    ("subagent_recovery", ["recovery"], case_subagent_recovery),
]


async def run() -> dict:
    get_settings.cache_clear()
    results = []
    for name, categories, fn in CASES:
        started = time.perf_counter()
        try:
            passed, detail = await fn()
        except Exception as exc:  # noqa: BLE001
            passed, detail = False, f"{type(exc).__name__}: {exc}"
        results.append(
            {
                "case": name,
                "categories": categories,
                "passed": passed,
                "detail": detail,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        )
        print(f"{'PASS' if passed else 'FAIL'} {name}: {detail}")

    return {
        "suite": "agent_offline",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n": len(results),
        "summary": summarize(results),
        "cases": results,
    }


def render_report(result: dict) -> str:
    s = result["summary"]
    lines = [
        "# Agent 行为评测（离线）",
        "",
        "## 设置",
        f"- 用例数：{result['n']}",
        "- 模型：FakeChatModel（不调真实 API，结果可复现）",
        "- 图：真实 `build_supervisor_graph` + `build_subagent`，只替换模型",
        f"- 时间：{result['created_at']}",
        "",
        "## 汇总",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 通过率 | {s['pass_rate']:.2%} |",
        f"| 路由准确率 | {_fmt(s.get('routing_accuracy'))} |",
        f"| 并行正确率 | {_fmt(s.get('parallel_correctness'))} |",
        f"| 审批合规率 | {_fmt(s.get('approval_compliance'))} |",
        f"| 续跑成功率 | {_fmt(s.get('recovery_success'))} |",
        f"| 平均耗时 | {s['avg_latency_ms']} ms |",
        "",
        "## 用例",
        "",
        "| 用例 | 结果 | 说明 | 耗时 |",
        "|---|---|---|---|",
    ]
    for case in result["cases"]:
        lines.append(
            f"| {case['case']} | {'PASS' if case['passed'] else 'FAIL'} | "
            f"{case['detail']} | {case['latency_ms']} ms |"
        )
    lines += [
        "",
        "## 说明",
        "",
        "- 这组指标只衡量**编排层**：路由、并发、审批、续跑；回答质量不在范围内。",
        "- FakeChatModel 没有工具绑定能力，生产链路上的工具 schema 由真实模型处理。",
        "- HITL 与续跑依赖 checkpointer；没有 checkpointer 时续跑会退化成整段重放。",
        "",
    ]
    return "\n".join(lines)


def _fmt(value) -> str:
    return "—" if value is None else f"{value:.2%}"


def main() -> None:
    result = asyncio.run(run())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = RESULTS_DIR / f"agent_offline_{stamp}.json"
    report_path = REPORTS_DIR / "agent_offline.md"
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path.write_text(render_report(result), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print("结果：", result_path)
    print("报告：", report_path)


if __name__ == "__main__":
    main()
