"""Run budget-matched continuation diagnostics on frozen observations."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from app.agent.context.evidence_store import EvidenceStore
from app.agent.context.strategies.v2_llm_summarize import LLMSummarizeStrategy
from app.agent.context.strategies.v3_hierarchical import HierarchicalStrategy
from app.agent.context.strategies.v4_evidence import EvidenceContextStrategy
from evals.expanded.context_continuation import (
    REPO,
    cases,
    evidence_complete,
    trajectory,
)


class ExtractiveFixture:
    """Quote the first sentence of each presented tool observation; no gold inputs."""

    def invoke(self, messages):
        lines = messages[-1].content.splitlines()
        quotes = list(
            dict.fromkeys(
                line.split("] ", 1)[-1].split("。", 1)[0] + "。"
                if "。" in line
                else line.split("] ", 1)[-1]
                for line in lines
                if line.startswith("[工具[")
            )
        )
        if "JSON" in messages[0].content:
            text = json.dumps(
                {"facts": [{"fact": quote} for quote in quotes]}, ensure_ascii=False
            )
        else:
            text = "\n".join(quotes)
        return AIMessage(content=text)


def run(rows, output, *, budgets, tools_limit, summary_model):
    v3 = HierarchicalStrategy()
    v3.store = EvidenceStore(output.parent / "context_replay_archive")
    methods = {
        "v2": LLMSummarizeStrategy(),
        "v3": v3,
        "mask": EvidenceContextStrategy(recover=False, mask_only=True),
        "state_only": EvidenceContextStrategy(recover=False),
        "state_recovery": EvidenceContextStrategy(),
    }
    records = []
    for row in rows:
        messages = trajectory(row)
        for budget in budgets:
            for name, strategy in methods.items():
                start = time.perf_counter()
                result = strategy.compress(
                    messages,
                    max_tokens=budget,
                    max_tool_tokens=tools_limit,
                    thread_id=row.id,
                )
                elapsed = (time.perf_counter() - start) * 1000
                record = {
                    "id": row.id,
                    "track": row.track,
                    "split": row.split,
                    "state": row.state,
                    "budget": budget,
                    "method": name,
                    "summary_model": summary_model,
                    "evidence_complete": evidence_complete(row, result.messages),
                    "before_tokens": result.before_tokens,
                    "input_tokens": result.after_tokens,
                    "over_budget": result.after_tokens > budget,
                    "ms": round(elapsed, 3),
                    "recovered_evidence": result.recovered_evidence,
                    "summary_used": result.summary_used,
                }
                records.append(record)
    output.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf8",
    )
    return records


def print_summary(records):
    groups = defaultdict(list)
    for row in records:
        if row["split"] == "holdout":
            groups[row["budget"], row["method"]].append(row)
    print(
        "budget method evidence/total report answerable-synthetic insufficient-synthetic avg-input over p95-ms"
    )
    for (budget, method), rows in groups.items():
        report = [row for row in rows if row["track"] == "report"]
        enough = [
            row
            for row in rows
            if row["track"] != "report" and row["state"] == "answerable"
        ]
        missing = [row for row in rows if row["state"] == "insufficient"]

        def rate(group):
            return f"{sum(row['evidence_complete'] for row in group)}/{len(group)}"

        print(
            budget,
            method,
            rate(rows),
            rate(report),
            rate(enough),
            rate(missing),
            round(statistics.mean(row["input_tokens"] for row in rows), 1),
            sum(row["over_budget"] for row in rows),
            round(statistics.quantiles([row["ms"] for row in rows], n=20)[18], 1)
            if len(rows) >= 2
            else rows[0]["ms"],
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=REPO / "data" / "index_local")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", nargs="+", type=int, default=[450, 900])
    parser.add_argument("--tool-tokens", type=int, default=200)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fixture = types.ModuleType("app.agent.llm")
    fixture.model = ExtractiveFixture()
    with patch.dict(sys.modules, {"app.agent.llm": fixture}):
        records = run(
            cases(args.index),
            args.output,
            budgets=args.budgets,
            tools_limit=args.tool_tokens,
            summary_model="extractive",
        )
    print_summary(records)


if __name__ == "__main__":
    main()
