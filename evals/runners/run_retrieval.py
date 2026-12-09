"""
检索评测 runner。

用法：
    uv run python -m evals.runners.run_retrieval --version v1 --k 5
    uv run python -m evals.runners.run_retrieval --version v2 --k 5
    uv run python -m evals.runners.run_retrieval --version v3 --k 5

产物：
- evals/results/retrieval_{version}_{timestamp}.json
- evals/reports/retrieval_{version}.md

注意：这是小规模、人工可检查的评测（N=10），不是 benchmark。
报告里要写清 N、gold 标注方式和失败案例。
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

from app.config import PROJECT_ROOT, get_settings
from app.rag.pipeline import RagPipeline, get_pipeline
from evals.metrics.retrieval import aggregate, evaluate_case

DATASET = PROJECT_ROOT / "evals" / "datasets" / "retrieval.jsonl"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
REPORTS_DIR = PROJECT_ROOT / "evals" / "reports"


def load_cases(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run(
    version: str,
    k: int,
    index_dir: str | None = None,
    *,
    rerank: bool = True,
    dense_only: bool = False,
    label: str | None = None,
) -> dict:
    cases = load_cases(DATASET)
    settings = get_settings()
    pipeline = RagPipeline(
        index_dir or settings.rag_index_dir,
        version=version,
        rerank=rerank,
        dense_only=dense_only,
    )
    pipeline_label = label or version

    case_results = []
    for case in cases:
        payload = pipeline.search_payload(case["query"], top_k=k)
        hits = payload["results"]
        metrics = evaluate_case(hits, case["gold"], k)
        case_results.append(
            {
                "id": case["id"],
                "query": case["query"],
                "gold": case["gold"],
                "metrics": metrics,
                "hits": [
                    {
                        "title": hit.get("title"),
                        "page": hit.get("page"),
                        "score": hit.get("score"),
                        "citation_id": hit.get("citation_id"),
                    }
                    for hit in hits
                ],
            }
        )

    summary = aggregate([item["metrics"] for item in case_results])
    return {
        "suite": "retrieval",
        "version": version,
        "label": pipeline_label,
        "rerank": rerank,
        "dense_only": dense_only,
        "k": k,
        "n": len(cases),
        "index": pipeline.index.meta,
        "settings": {
            "rag_version": get_settings().rag_version,
            "embedding_backend": get_settings().embedding_backend,
            "rag_enable_query_rewrite": get_settings().rag_enable_query_rewrite,
            "index_dir": str(pipeline.index_dir),
        },
        "summary": summary,
        "cases": case_results,
    }


def render_report(result: dict) -> str:
    lines = [
        f"# Retrieval 评测：{result['version']}",
        "",
        "## 设置",
        f"- 数据集：`evals/datasets/retrieval.jsonl`（N={result['n']}）",
        f"- top-k：{result['k']}",
        f"- 索引：`{result['index'].get('chunker')}` / embedder=`{result['index'].get('embedder')}` / chunks={result['index'].get('chunk_count')}",
        "- gold：人工标注的文档标题 + 页码；命中任一 gold 页即算相关",
        "",
        "## 汇总",
        "",
        "| 指标 | 值 |",
        "|---|---|",
    ]
    for key, value in result["summary"].items():
        lines.append(f"| {key} | {value:.4f} |")

    lines.extend(["", "## 逐题结果", "", "| id | query | R@k | MRR | nDCG | first_rel |", "|---|---|---|---|---|---|"])
    for case in result["cases"]:
        m = case["metrics"]
        lines.append(
            f"| {case['id']} | {case['query'][:28]} | {m['recall']:.2f} | "
            f"{m['mrr']:.2f} | {m['ndcg']:.2f} | {m['first_relevant_rank']} |"
        )

    lines.extend(["", "## 失败案例", ""])
    failures = [c for c in result["cases"] if c["metrics"]["recall"] == 0]
    if not failures:
        lines.append("无（top-k 内均命中 gold）")
    else:
        for case in failures:
            lines.append(f"- `{case['id']}` {case['query']}")
            for hit in case["hits"][:3]:
                lines.append(f"  - 命中：{hit['title']} p{hit['page']} score={hit['score']}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1", "v2", "v3"], default="v2")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--index", default=None, help="索引目录；默认 data/index")
    parser.add_argument("--no-rerank", action="store_true", help="关闭启发式重排")
    parser.add_argument("--dense-only", action="store_true", help="只用向量召回")
    parser.add_argument("--llm-rerank", action="store_true", help="启用 LLM 重排")
    parser.add_argument("--label", default=None, help="实验标签，写进结果")
    args = parser.parse_args()

    if args.llm_rerank:
        import os

        os.environ["RAG_ENABLE_LLM_RERANK"] = "true"
        get_settings.cache_clear()

    result = run(
        args.version,
        args.k,
        args.index,
        rerank=not args.no_rerank,
        dense_only=args.dense_only,
        label=args.label,
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    result_path = RESULTS_DIR / f"retrieval_{args.version}_{stamp}.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = REPORTS_DIR / f"retrieval_{args.version}.md"
    report_path.write_text(render_report(result), encoding="utf-8")

    print(f"version={args.version} k={args.k} n={result['n']}")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"结果：{result_path}")
    print(f"报告：{report_path}")


if __name__ == "__main__":
    main()
