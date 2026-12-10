"""Exercise the three context strategies with a fixed offline extractive backend."""

import json
import os
import re
import sys
from contextlib import nullcontext
import time
import types
from common import RESULTS, save
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from app.agent.context.token_counter import count_message_tokens
from app.agent.context.strategies.v1_truncate import TruncateStrategy
from app.agent.context.strategies.v2_llm_summarize import LLMSummarizeStrategy
from app.agent.context.strategies.v3_hierarchical import HierarchicalStrategy

TASKS = [
    ("退货处理", "处理时限", "小时", "质检单"),
    ("补货计划", "安全库存", "件", "库存台账"),
    ("营销投放", "预算上限", "万元", "审批单"),
    ("门店排班", "值班人数", "人", "排班表"),
    ("技术采购", "交付周期", "天", "采购合同"),
    ("流量监控", "响应上限", "毫秒", "监控周报"),
    ("物流复盘", "配送半径", "公里", "履约台账"),
    ("经销结算", "账期", "天", "结算协议"),
    ("质检抽查", "抽检数量", "箱", "抽样方案"),
    ("直播选品", "样品上限", "套", "选品纪要"),
]
STAGES = (
    "明确范围 核对数据 检查异常 对照上期 查找来源 复核统计 记录风险 核验进度".split()
)


class ExtractiveBackend:
    """Input-only sentence selection. No access to case annotations."""

    def invoke(self, messages):
        text = messages[-1].content
        lines = [s.strip() for s in text.splitlines() if s.startswith("[工具[")]
        unique = []
        for line in reversed(lines):
            sentence = line.split("] ", 1)[-1].split("。")[0]
            if re.search(r"\d", sentence) and sentence not in unique:
                unique.append(sentence)
        chosen = list(reversed(unique[:8]))
        if "JSON" in messages[0].content:
            answer = json.dumps(
                dict(facts=[dict(fact=x) for x in chosen]), ensure_ascii=False
            )
        else:
            answer = "。".join(chosen)[:400]
        return AIMessage(content=answer)


def main():
    module = types.ModuleType("app.agent.llm")
    module.model = ExtractiveBackend()
    sys.modules["app.agent.llm"] = module
    cases = []
    rows = []
    with nullcontext(RESULTS / "runtime") as tmp:
        os.environ["DATA_DIR"] = str(tmp)
        methods = dict(
            v1=TruncateStrategy(),
            v2_fixture=LLMSummarizeStrategy(),
            v3_fixture=HierarchicalStrategy(),
        )
        for turns in (8, 12, 16):
            for position in ("front", "middle", "tail", "spread"):
                slots = {
                    "front": [0, 1, 2],
                    "middle": [turns // 2 - 1, turns // 2, turns // 2 + 1],
                    "tail": [turns - 3, turns - 2, turns - 1],
                    "spread": [0, turns // 2, turns - 1],
                }[position]
                for topic, metric, unit, source in TASKS:
                    i = len(cases) + 1
                    cid = f"X{i:03}"
                    old = f"{metric}初稿为{90 + i}{unit}"
                    valid = f"{metric}修订为{140 + i}{unit}"
                    ref = f"{source}编号为S{i:03}"
                    scope = f"统计范围仅含{['直营网点', '签约渠道', '试点门店', '已验收批次'][i % 4]}"
                    notes = [old, valid, ref + "，" + scope]
                    messages = [
                        SystemMessage(
                            content="你负责业务复核，输出时使用最新核定口径。"
                        )
                    ]
                    for j in range(turns):
                        messages.append(
                            HumanMessage(content=f"关于{topic}，请{STAGES[j % 8]}。")
                        )
                        messages.append(
                            AIMessage(
                                content="我来查询业务记录。",
                                tool_calls=[dict(name="search", args={}, id=f"q{j}")],
                            )
                        )
                        info = (
                            notes[slots.index(j)]
                            if j in slots
                            else f"旁证：上期其他渠道样本共{j + 11}批"
                        )
                        messages.append(
                            ToolMessage(
                                content=info
                                + "。\n"
                                + (
                                    "资料仅用于核对处理过程，仍需结合业务日期、采样范围和更新记录作出判断。"
                                    * 14
                                ),
                                tool_call_id=f"q{j}",
                                name="search",
                            )
                        )
                        messages.append(AIMessage(content="已完成该轮核对。"))
                    messages.append(
                        HumanMessage(
                            content=f"请给出{topic}当前有效的{metric}，并说明来源编号和统计范围。"
                        )
                    )
                    truth = [valid, ref, scope]
                    cases.append(
                        dict(
                            id=cid,
                            turns=turns,
                            position=position,
                            topic=topic,
                            truth=truth,
                            old=old,
                            truth_turns=[slots[1] + 1, slots[2] + 1, slots[2] + 1],
                            messages=[
                                dict(role=m.type, content=m.content) for m in messages
                            ],
                        )
                    )
                    before = count_message_tokens(messages)
                    for budget in (900, 450):
                        for name in ("full", *methods):
                            start = time.perf_counter()
                            if name == "full":
                                output = messages
                                used = False
                            else:
                                result = methods[name].compress(
                                    messages,
                                    max_tokens=budget,
                                    max_tool_tokens=200,
                                    thread_id=cid,
                                )
                                output = result.messages
                                used = result.summary_used
                            ms = (time.perf_counter() - start) * 1000
                            text = "\n".join(m.content for m in output)
                            after = count_message_tokens(output)
                            hits = [s in text for s in truth]
                            rows.append(
                                dict(
                                    id=cid,
                                    position=position,
                                    budget=budget,
                                    method=name,
                                    before=before,
                                    after=after,
                                    reduction=1 - after / before,
                                    retained=sum(hits) / 3,
                                    probe=all(hits),
                                    obsolete_only=old in text and valid not in text,
                                    over=after > budget,
                                    summary=used,
                                    ms=ms,
                                    flags=hits,
                                )
                            )
    save("context_cases.jsonl", cases)
    save("context_results.jsonl", rows)


if __name__ == "__main__":
    main()
