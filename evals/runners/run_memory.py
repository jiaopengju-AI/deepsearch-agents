"""
记忆评测（组件级）。

两种模式：
1. `--mode rule`：用数据集里的 candidates 直接喂给 MemoryManager，
   验证去重/冲突/检索/注入逻辑；不调用 LLM，快且稳定。
2. `--mode llm`：用真实 MemoryExtractor 从任务文本抽取；更接近线上，
   但会有模型波动和成本。

指标：
- recall：期望记忆是否出现在注入块；
- stale：改口后旧记忆是否仍 active；
- negative：不该记的内容是否被注入；
- overhead：注入块字符数。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.agent.memory.manager import MemoryManager
from app.agent.memory.schemas import MemoryCandidate, MemoryType
from app.agent.memory.store import InMemoryMemoryStore
from app.config import PROJECT_ROOT

DATASET = PROJECT_ROOT / "evals" / "datasets" / "memory.jsonl"
REPORTS_DIR = PROJECT_ROOT / "evals" / "reports"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"


class RuleExtractor:
    """按当前 scenario 返回预设 candidates。"""

    def __init__(self):
        self.items: list[MemoryCandidate] = []

    def set(self, items: list[dict]):
        self.items = [MemoryCandidate(**item) for item in items]

    def extract(self, **kwargs):
        return self.items


def _active_contents(store: InMemoryMemoryStore, user_id: str) -> str:
    return "\n".join(item.content for item in store.list(user_id))


def run_case(case: dict, mode: str) -> dict:
    store = InMemoryMemoryStore()
    if mode == "rule":
        extractor = RuleExtractor()
    else:
        from app.agent.memory.extractor import MemoryExtractor

        extractor = MemoryExtractor()
    manager = MemoryManager(store=store, extractor=extractor)

    if mode == "rule":
        extractor.set(case["session1"].get("candidates", []))
    manager.write_from_task(
        case["user_id"],
        f"{case['id']}_s1",
        task_query=case["session1"]["task_query"],
        final_answer=case["session1"]["final_answer"],
    )

    context = manager.read_for_task(
        case["user_id"],
        case["session2_query"],
        max_chars=1200,
    )
    expected = case.get("expect_contains", [])
    recall = all(term in context for term in expected) if expected else True
    negative_ok = all(
        term not in context for term in case.get("expect_not_contains", [])
    )

    change_ok = True
    if "change" in case:
        if mode == "rule":
            extractor.set(case["change"].get("candidates", []))
        manager.write_from_task(
            case["user_id"],
            f"{case['id']}_s2",
            task_query=case["change"]["task_query"],
            final_answer=case["change"]["final_answer"],
        )
        active = _active_contents(store, case["user_id"])
        change_ok = all(
            term in active for term in case.get("expect_after_change_contains", [])
        )
        # 旧记忆应被 supersede，不再 active
        stale_ok = all(
            term not in active for term in case.get("expect_superseded_contains", [])
        )
        stale_rate = 0.0 if stale_ok else 1.0
    else:
        stale_rate = 0.0

    return {
        "id": case["id"],
        "mode": mode,
        "context": context,
        "recall": 1.0 if recall else 0.0,
        "negative_ok": 1.0 if negative_ok else 0.0,
        "change_ok": 1.0 if change_ok else 0.0,
        "stale_rate": stale_rate,
        "overhead_chars": len(context),
        "active_memories": len(store.list(case["user_id"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["rule", "llm"], default="rule")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cases = [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        cases = cases[: args.limit]
    results = [run_case(case, args.mode) for case in cases]
    n = len(results)
    summary = {
        "recall": sum(item["recall"] for item in results) / n,
        "negative_ok": sum(item["negative_ok"] for item in results) / n,
        "change_ok": sum(item["change_ok"] for item in results) / n,
        "stale_rate": sum(item["stale_rate"] for item in results) / n,
        "avg_overhead_chars": sum(item["overhead_chars"] for item in results) / n,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"mode": args.mode, "n": n, "summary": summary, "cases": results}
    result_path = RESULTS_DIR / f"memory_{args.mode}.json"
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# Memory 评测（mode={args.mode}, N={n}）",
        "",
        "| 指标 | 值 |",
        "|---|---|",
    ]
    for key, value in summary.items():
        lines.append(f"| {key} | {value:.4f} |")
    lines.extend(["", "## 逐题", "", "| id | recall | negative | change | stale | overhead |", "|---|---|---|---|---|---|"])
    for item in results:
        lines.append(
            f"| {item['id']} | {item['recall']:.0f} | {item['negative_ok']:.0f} | "
            f"{item['change_ok']:.0f} | {item['stale_rate']:.0f} | {item['overhead_chars']} |"
        )
    lines.extend(["", "## 注入示例", ""])
    for item in results[:2]:
        lines.append(f"### {item['id']}\n```\n{item['context']}\n```")
    report_path = REPORTS_DIR / f"memory_{args.mode}.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"结果：{result_path}")
    print(f"报告：{report_path}")


if __name__ == "__main__":
    main()
