"""
上下文策略评测（组件级，不需要 Agent）。

比上一版更"厚"的地方：
1. 场景从 2 个扩到 8 个：8/12/16 轮 × 事实位置（前段/中段/分散）；
2. 指标补上"分位置保留率"和压缩耗时，能看出"摘要是否只保住了开头"；
3. 每个场景的事实都带唯一数字，避免跨场景串味。

注意：v2/v3 会调用 LLM 做摘要/抽取，失败时会降级；报告里会单独统计 summary_used。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent.context.strategies.v1_truncate import TruncateStrategy
from app.agent.context.strategies.v2_llm_summarize import LLMSummarizeStrategy
from app.agent.context.strategies.v3_hierarchical import HierarchicalStrategy
from app.config import PROJECT_ROOT

REPORTS_DIR = PROJECT_ROOT / "evals" / "reports"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"

SCENARIOS = [
    ("s08_front", 8, "front"),
    ("s08_mid", 8, "middle"),
    ("s12_front", 12, "front"),
    ("s12_mid", 12, "middle"),
    ("s12_spread", 12, "spread"),
    ("s16_front", 16, "front"),
    ("s16_mid", 16, "middle"),
    ("s16_spread", 16, "spread"),
]


def make_facts(idx: int) -> list[dict]:
    """每条事实的 key 唯一，避免不同场景互相"命中"。"""
    facts = []
    for i in range(1, 6):
        revenue = f"{idx * 10 + i}.{i}"
        facts.append(
            {
                "text": f"关键事实{i}：{2020 + i}年Q{i % 4 + 1}营收为{revenue}亿元，来源S{i}",
                "keys": [f"{revenue}亿元", f"S{i}"],
            }
        )
    return facts


def fact_turns(turns: int, position: str) -> list[int]:
    """返回 5 条事实分别放在第几轮（1-based）。"""
    if position == "front":
        return [1, 2, 3, 4, 5]
    if position == "middle":
        start = max(1, turns // 2 - 2)
        return list(range(start, start + 5))
    # spread：均匀铺开
    step = max(1, turns // 5)
    return [min(turns, 1 + i * step) for i in range(5)]


def build_messages(scenario_idx: int, turns: int, position: str) -> tuple[list, list[dict]]:
    facts = make_facts(scenario_idx)
    placed = fact_turns(turns, position)
    messages = [SystemMessage(content="你是金融与电商研究助手，必须保留数字和引用。")]
    for turn in range(1, turns + 1):
        messages.append(HumanMessage(content=f"第{turn}轮：请分析主题{turn}，关注数字、来源和结论。"))
        messages.append(AIMessage(content=f"我来检索主题{turn}。"))
        if turn in placed:
            fact = facts[placed.index(turn)]
            fact_text = fact["text"]
        else:
            fact_text = f"补充信息{turn}：本段没有需要长期保留的数字。"
        # 注意：工具输出会先被截断到 max_tool_tokens 对应字符数，
        # 如果关键事实放在几百字填充之后，它会在"压缩"之前就被截掉，
        # 评测就变成在测截断而不是测压缩。所以事实放最前，填充控制在阈值内。
        filler = "背景资料：" + ("行业数据与政策描述。" * 25)
        messages.append(
            ToolMessage(
                content=f"{fact_text}\n{filler}\n结论：主题{turn}需要持续跟踪。",
                tool_call_id=f"call_{scenario_idx}_{turn}",
                name="search",
            )
        )
        messages.append(AIMessage(content=f"第{turn}轮小结：已记录。"))
    messages.append(HumanMessage(content="请总结前几轮的关键数字和来源。"))
    return messages, facts


def run_strategy(strategy, messages, facts, max_tokens=900, max_tool_tokens=200, thread_id="ctx_eval"):
    started = time.perf_counter()
    result = strategy.compress(
        messages,
        max_tokens=max_tokens,
        max_tool_tokens=max_tool_tokens,
        thread_id=thread_id,
    )
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    text = "\n".join(
        str(getattr(message, "content", "")) for message in result.messages
    )
    retained_flags = [
        all(key in text for key in fact["keys"]) for fact in facts
    ]
    retained = sum(retained_flags)
    third = max(1, len(retained_flags) // 3)
    return {
        "before_tokens": result.before_tokens,
        "after_tokens": result.after_tokens,
        "token_reduction": round(1 - result.after_tokens / max(1, result.before_tokens), 4),
        "needle_retention": round(retained / len(facts), 4),
        "retained_facts": retained,
        "retention_front": round(sum(retained_flags[:third]) / third, 4),
        "retention_middle": round(
            sum(retained_flags[third : 2 * third]) / max(1, third), 4
        ),
        "retention_end": round(
            sum(retained_flags[2 * third :]) / max(1, len(retained_flags) - 2 * third), 4
        ),
        "dropped_turns": result.dropped_turns,
        "truncated_tools": result.truncated_tools,
        "summary_used": result.summary_used,
        "latency_ms": latency_ms,
    }


def _avg(rows, key):
    return round(sum(r[key] for r in rows) / len(rows), 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 个场景")
    args = parser.parse_args()

    scenarios = SCENARIOS[: args.limit] if args.limit else SCENARIOS
    strategies = {
        "v1_truncate": TruncateStrategy(),
        "v2_llm_summarize": LLMSummarizeStrategy(),
        "v3_hierarchical": HierarchicalStrategy(),
    }

    details: dict[str, list[dict]] = {name: [] for name in strategies}
    for idx, (name, turns, position) in enumerate(scenarios):
        messages, facts = build_messages(idx, turns, position)
        for strategy_name, strategy in strategies.items():
            try:
                row = run_strategy(
                    strategy,
                    messages,
                    facts,
                    thread_id=f"ctx_{strategy_name}_{name}",
                )
                row.update({"scenario": name, "turns": turns, "position": position})
            except Exception as exc:  # noqa: BLE001
                row = {
                    "scenario": name,
                    "turns": turns,
                    "position": position,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            details[strategy_name].append(row)

    summary = {}
    for strategy_name, rows in details.items():
        valid = [r for r in rows if "error" not in r]
        if not valid:
            summary[strategy_name] = {"error": rows[0].get("error", "all failed")}
            continue
        summary[strategy_name] = {
            "n": len(valid),
            "token_reduction": _avg(valid, "token_reduction"),
            "needle_retention": _avg(valid, "needle_retention"),
            "min_retention": round(min(r["needle_retention"] for r in valid), 4),
            "retention_front": _avg(valid, "retention_front"),
            "retention_middle": _avg(valid, "retention_middle"),
            "retention_end": _avg(valid, "retention_end"),
            "avg_dropped_turns": round(_avg(valid, "dropped_turns"), 2),
            "avg_truncated_tools": round(_avg(valid, "truncated_tools"), 2),
            "summary_used_rate": round(
                sum(1 for r in valid if r["summary_used"]) / len(valid), 2
            ),
            "avg_latency_ms": round(_avg(valid, "latency_ms"), 1),
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_scenarios": len(scenarios),
        "scenarios": [s[0] for s in scenarios],
        "summary": summary,
        "details": details,
    }
    result_path = RESULTS_DIR / "context.json"
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# Context 评测（scenarios={len(scenarios)}，8/12/16 轮 × 前/中/分散）",
        "",
        "## 汇总",
        "",
        "| 策略 | token 降幅 | 事实保留 | 最低保留 | 前段 | 中段 | 尾段 | 丢弃轮次 | 摘要使用 | 耗时(ms) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, item in summary.items():
        if "error" in item:
            lines.append(f"| {name} | ERROR: {item['error']} | | | | | | | | |")
            continue
        lines.append(
            f"| {name} | {item['token_reduction']:.2%} | {item['needle_retention']:.2%} | "
            f"{item['min_retention']:.2%} | {item['retention_front']:.0%} | "
            f"{item['retention_middle']:.0%} | {item['retention_end']:.0%} | "
            f"{item['avg_dropped_turns']} | {item['summary_used_rate']:.0%} | "
            f"{item['avg_latency_ms']} |"
        )

    lines += ["", "## 逐场景（事实保留率）", "", "| 场景 | v1 | v2 | v3 |", "|---|---|---|---|"]
    by_scenario: dict[str, dict[str, float]] = {}
    for name, rows in details.items():
        for row in rows:
            if "error" in row:
                continue
            by_scenario.setdefault(row["scenario"], {})[name] = row["needle_retention"]
    for scenario in [s[0] for s in scenarios]:
        row = by_scenario.get(scenario, {})
        lines.append(
            f"| {scenario} | {row.get('v1_truncate', 0):.0%} | "
            f"{row.get('v2_llm_summarize', 0):.0%} | {row.get('v3_hierarchical', 0):.0%} |"
        )
    lines += [
        "",
        "## 读法",
        "",
        "- 前段/中段/尾段是**事实在对话中的位置**，用来验证 Lost in the Middle；",
        "- 最低保留率比平均值更能暴露问题：平均 100% 也可能有单个场景全丢；",
        "- v2/v3 依赖 LLM，耗时和结果会受限流影响，失败时 summary_used 会是 0。",
        "",
    ]
    report_path = REPORTS_DIR / "context.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"结果：{result_path}")
    print(f"报告：{report_path}")


if __name__ == "__main__":
    main()
