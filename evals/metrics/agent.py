"""Agent 行为评测的指标聚合。"""

from __future__ import annotations

from typing import Any

CATEGORY_METRICS = {
    "routing": "routing_accuracy",
    "parallel": "parallel_correctness",
    "approval": "approval_compliance",
    "recovery": "recovery_success",
}


def summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(cases)
    passed = sum(1 for c in cases if c.get("passed"))
    summary: dict[str, Any] = {
        "cases": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "avg_latency_ms": round(
            sum(float(c.get("latency_ms", 0.0)) for c in cases) / total, 1
        )
        if total
        else 0.0,
    }
    for category, key in CATEGORY_METRICS.items():
        subset = [c for c in cases if category in (c.get("categories") or [])]
        summary[key] = (
            round(sum(1 for c in subset if c.get("passed")) / len(subset), 4)
            if subset
            else None
        )
    return summary
