"""检索消融矩阵：一次跑完所有变体，输出一张对比表。

为什么单独做：
- 单配置 runner 一次只出一个数，比较要手工拼；
- 这里固定数据集、k、索引，只改变量（召回方式/权重/重排/切片），
  结果直接落成 Markdown 表，方便贴进文档和简历。

用法：
    uv run python -m evals.runners.run_retrieval_matrix
    uv run python -m evals.runners.run_retrieval_matrix --with-llm   # 加 LLM 重排（慢、要额度）
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

from app.config import PROJECT_ROOT, get_settings
from app.rag.pipeline import RagPipeline
from evals.metrics.retrieval import aggregate, evaluate_case

DATASET = PROJECT_ROOT / "evals" / "datasets" / "retrieval.jsonl"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
REPORTS_DIR = PROJECT_ROOT / "evals" / "reports"

# name, version, index, dense_only, rerank, env overrides
CONFIGS = [
    ("bm25", "v1", "data/index_local", False, False, {}),
    ("dense", "v2", "data/index_local", True, False, {}),
    ("hybrid_1:1", "v2", "data/index_local", False, False, {}),
    ("hybrid_2:1", "v2", "data/index_local", False, False, {"RAG_BM25_WEIGHT": "2.0"}),
    ("hybrid_2:1+rerank", "v2", "data/index_local", False, True, {"RAG_BM25_WEIGHT": "2.0"}),
    ("v3_parent_child", "v3", "data/index_v3_local", False, True, {"RAG_BM25_WEIGHT": "2.0"}),
    (
        "v3_parent_child+rewrite",
        "v3",
        "data/index_v3_local",
        False,
        True,
        {"RAG_BM25_WEIGHT": "2.0", "RAG_ENABLE_QUERY_REWRITE": "true"},
    ),
]

LLM_CONFIG = (
    "hybrid_2:1+llm_rerank",
    "v2",
    "data/index_local",
    False,
    True,
    {"RAG_BM25_WEIGHT": "2.0", "RAG_ENABLE_LLM_RERANK": "true"},
)


def load_cases() -> list[dict]:
    return [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def difficulty(case: dict) -> str:
    if case.get("difficulty"):
        return case["difficulty"]
    query = case["query"]
    if re.search(r"\d", query):
        return "numeric"
    if re.search(r"和|与|对比|差异", query):
        return "multi_entity"
    return "single"


def run_one(config, cases, k: int) -> dict:
    name, version, index, dense_only, rerank, env = config
    for key, value in env.items():
        os.environ[key] = value
    get_settings.cache_clear()

    pipeline = RagPipeline(
        PROJECT_ROOT / index, version=version, rerank=rerank, dense_only=dense_only
    )
    rows = []
    for case in cases:
        payload = pipeline.search_payload(case["query"], top_k=k)
        metrics = evaluate_case(payload["results"], case["gold"], k)
        metrics["difficulty"] = difficulty(case)
        rows.append(metrics)

    summary = aggregate(rows)
    by_diff = {}
    for level in ("single", "numeric", "multi_entity"):
        subset = [r for r in rows if r["difficulty"] == level]
        if subset:
            by_diff[level] = aggregate(subset)

    return {
        "name": name,
        "version": version,
        "index": index,
        "dense_only": dense_only,
        "rerank": rerank,
        "env": env,
        "n": len(rows),
        "summary": summary,
        "by_difficulty": by_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cases = load_cases()
    if args.limit:
        cases = cases[: args.limit]
    configs = list(CONFIGS) + ([LLM_CONFIG] if args.with_llm else [])

    results = []
    for config in configs:
        print(f"running {config[0]} ...", flush=True)
        try:
            results.append(run_one(config, cases, args.k))
        except Exception as exc:  # noqa: BLE001
            results.append({"name": config[0], "error": f"{type(exc).__name__}: {exc}"})

    payload = {
        "suite": "retrieval_matrix",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n": len(cases),
        "k": args.k,
        "configs": results,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = RESULTS_DIR / f"retrieval_matrix_{stamp}.json"
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# 检索消融矩阵（N={len(cases)}，k={args.k}）",
        "",
        "| 配置 | Recall@k | Precision@k | MRR | nDCG@k |",
        "|---|---|---|---|---|",
    ]
    for item in results:
        if "error" in item:
            lines.append(f"| {item['name']} | ERROR | {item['error']} | | |")
            continue
        s = item["summary"]
        lines.append(
            f"| {item['name']} | {s['recall']:.4f} | {s['precision']:.4f} | "
            f"{s['mrr']:.4f} | {s['ndcg']:.4f} |"
        )

    lines += ["", "## 分难度（Recall / MRR）", "", "| 配置 | single | numeric | multi_entity |", "|---|---|---|---|"]
    for item in results:
        if "error" in item:
            continue
        cells = []
        for level in ("single", "numeric", "multi_entity"):
            row = item["by_difficulty"].get(level)
            cells.append("—" if not row else f"{row['recall']:.2f} / {row['mrr']:.2f}")
        lines.append(f"| {item['name']} | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines += [
        "",
        "## 配置说明",
        "",
        "- `bm25`：只用稀疏检索；",
        "- `dense`：只用本地 BGE 向量；",
        "- `hybrid_*`：RRF 融合，数字是 BM25:dense 的权重；",
        "- `+rerank`：启发式重排（词面覆盖 + 标题命中）；",
        "- `v3_parent_child`：child 检索、parent 展开；",
        "- `+rewrite`：multi-query，原 query 权重 2.0；",
        "- `+llm_rerank`：LLM 给候选打分（成本高，单独一列）。",
        "",
    ]
    report_path = REPORTS_DIR / "retrieval_matrix.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("结果：", result_path)
    print("报告：", report_path)


if __name__ == "__main__":
    main()
