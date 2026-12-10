from common import REPO, read, save
import math
import os
import re
import time
from app.config import get_settings
from app.rag.pipeline import RagPipeline
from evals.runners.run_retrieval_matrix import CONFIGS


class ClauseRewrite:
    def rewrite(self, q):
        return [x for x in re.split("[，？；。]", q) if len(x) >= 6 and x != q][:3]


def main():
    cases = read("retrieval_cases.jsonl")
    rows = []
    for name, version, index, dense, rerank, env in CONFIGS:
        os.environ.update(
            RAG_BM25_WEIGHT="1",
            RAG_DENSE_WEIGHT="1",
            RAG_ENABLE_QUERY_REWRITE="false",
            RAG_ENABLE_LLM_RERANK="false",
        )
        os.environ.update(env)
        get_settings.cache_clear()
        pipe = RagPipeline(
            REPO / index, version=version, dense_only=dense, rerank=rerank
        )
        if "rewrite" in name:
            pipe.rewriter = ClauseRewrite()
            name += "_clause_fixture"
        for c in cases:
            start = time.perf_counter()
            hits = pipe.search(c["query"], top_k=5, candidate_k=20)
            ms = (time.perf_counter() - start) * 1000
            pages = [
                (h.chunk.metadata["title"], h.chunk.metadata["page"]) for h in hits
            ]
            gold = {(g["title"], p) for g in c["gold"] for p in g["pages"]}
            flags = [p in gold and p not in pages[:i] for i, p in enumerate(pages)]
            count = sum(flags)
            dcg = sum(x / math.log2(i + 2) for i, x in enumerate(flags))
            rows.append(
                dict(
                    id=c["id"],
                    method=name,
                    track=c["track"],
                    pages=pages,
                    hit=int(count > 0),
                    complete=int(count == len(gold)),
                    coverage=count / len(gold),
                    precision=count / 5,
                    mrr=1 / (flags.index(True) + 1) if count else 0,
                    ndcg=dcg
                    / sum(1 / math.log2(i + 2) for i in range(min(5, len(gold)))),
                    ms=ms,
                    chars=sum(len(h.chunk.text) for h in hits),
                )
            )
        save("retrieval_results.jsonl", rows)


if __name__ == "__main__":
    main()
