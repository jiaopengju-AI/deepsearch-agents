"""Compare three retrieval policies against the same local v2 index."""

import os
from collections import defaultdict
from statistics import mean, quantiles
from time import perf_counter

from common import REPO, read, save

from app.config import get_settings
from app.rag.adaptive import search_with_evidence_check
from app.rag.pipeline import RagPipeline


def main():
    os.environ.update(
        RAG_BM25_WEIGHT="1",
        RAG_DENSE_WEIGHT="1",
        RAG_ENABLE_QUERY_REWRITE="false",
        RAG_ENABLE_LLM_RERANK="false",
    )
    get_settings.cache_clear()
    pipeline = RagPipeline(REPO / "data/index_local", version="v2", rerank=False)

    def retrieve(query):
        return pipeline.search(query, top_k=20, candidate_k=20)

    rows = []
    for case in read("retrieval_cases.jsonl"):
        for mode in ("single", "fixed", "adaptive"):
            start = perf_counter()
            trace = search_with_evidence_check(case["query"], retrieve, mode=mode)
            elapsed = (perf_counter() - start) * 1000
            pages = [
                (hit.chunk.metadata.get("title"), hit.chunk.metadata.get("page"))
                for hit in trace.hits
            ]
            groups = case.get("evidence_groups", case["gold"])
            found = [
                any(
                    title == group["title"] and page in group["pages"]
                    for title, page in pages
                )
                for group in groups
            ]
            rows.append(
                dict(
                    id=case["id"],
                    track=case["track"],
                    mode=mode,
                    pages=pages,
                    hit=any(found),
                    complete=all(found),
                    coverage=mean(found),
                    queries=trace.queries,
                    requirements=trace.requirements,
                    first_pass_coverage=trace.first_pass_coverage,
                    promoted=trace.promoted,
                    ms=elapsed,
                )
            )
    save("adaptive_retrieval.jsonl", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["mode"], "all"].append(row)
        groups[row["mode"], row["track"]].append(row)
    print("mode track n hit complete coverage mean_calls promoted p95_ms")
    for (mode, track), items in groups.items():
        print(
            mode,
            track,
            len(items),
            sum(r["hit"] for r in items),
            sum(r["complete"] for r in items),
            round(mean(r["coverage"] for r in items), 4),
            round(mean(len(r["queries"]) for r in items), 3),
            sum(r["promoted"] for r in items),
            round(quantiles([r["ms"] for r in items], n=20)[18], 2),
        )


if __name__ == "__main__":
    main()
