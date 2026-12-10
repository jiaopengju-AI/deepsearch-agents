"""PAR²-RAG ablations on the frozen 24-case challenge corpus."""

import argparse
import json
import os
import re
from statistics import mean
from time import perf_counter
from urllib.parse import urlsplit

from common import RESULTS, save

from challenge_fixture import build_fixture

from app.config import get_settings
from app.rag.embedders.local_bge import LocalBGEEmbedder
from app.rag.index.manager import build_index
from app.rag.par2 import PLAN, run_par2
from app.rag.pipeline import RagPipeline

CODE = r"[A-Z]{2}-[0-9]{3}"


def fixture_controller(system, payload):
    """Deterministic backend for the synthetic prose, with no access to gold labels."""
    if system == PLAN:
        ids = re.findall(CODE, payload)
        queries = [f"生效审批附件 {code}" for code in ids]
        if not queries and "，" in payload:
            queries = [payload.split("，", 1)[0] + " 流程登记"]
        return json.dumps({"queries": queries}, ensure_ascii=False)

    data = json.loads(payload)
    question = data["question"]
    passages = data["passages"]
    known = list(dict.fromkeys(re.findall(CODE, question)))
    mappings = [
        (m.group(1), p["id"])
        for p in passages
        if (m := re.search(f"现行编号为 ({CODE})", p["text"]))
        and p["text"].split("。", 1)[0].removeprefix("当前流程登记：") in question
    ]
    if not known:
        known = list(dict.fromkeys(code for code, _ in mappings))
    active = {
        m.group(1): p["id"]
        for p in passages
        if (m := re.match(f"生效审批附件 ({CODE})", p["text"]))
    }
    selected = [i for code, i in mappings if code in known]
    selected += [active[code] for code in known if code in active]
    missing = next((code for code in known if code not in active), None)
    insufficient = "罚款" in question
    return json.dumps(
        {
            "selected": selected,
            "sufficient": bool(known) and missing is None and not insufficient,
            "next_query": f"生效审批附件 {missing}" if missing else "",
        },
        ensure_ascii=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", help="Model name served by a local OpenAI-compatible endpoint"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--suite", choices=["original", "expanded"], default="original")
    args = parser.parse_args()
    complete = fixture_controller
    backend = "fixture"
    if args.model:
        from langchain_openai import ChatOpenAI

        endpoint = urlsplit(args.base_url)
        if endpoint.hostname not in {"127.0.0.1", "::1"} or endpoint.scheme != "http":
            parser.error("--base-url must be a loopback HTTP endpoint")
        model = ChatOpenAI(
            model=args.model,
            base_url=args.base_url,
            api_key="local",
            temperature=0,
            max_retries=0,
            timeout=120,
        )

        def complete(system, payload):
            response = model.invoke([("system", system), ("human", payload)])
            return response.content if isinstance(response.content, str) else ""

        backend = "local_model"

    os.environ.update(
        RAG_BM25_WEIGHT="1",
        RAG_DENSE_WEIGHT="1",
        RAG_ENABLE_QUERY_REWRITE="false",
        RAG_ENABLE_LLM_RERANK="false",
    )
    get_settings.cache_clear()
    embedder = LocalBGEEmbedder(get_settings().local_embedding_dir)
    chunks, cases = build_fixture(expanded=args.suite == "expanded")
    assert len(cases) == (120 if args.suite == "expanded" else 24)
    assert len({case["id"] for case in cases}) == len(cases)
    assert len({case["query"] for case in cases}) == len(cases)
    index_dir = RESULTS / f"par2_{args.suite}_index"
    build_index(chunks, embedder, index_dir, version="v2", chunker="fixture")
    pipeline = RagPipeline(index_dir, version="v2", embedder=embedder, rerank=False)

    def retrieve(query):
        return pipeline.search(query, top_k=20, candidate_k=20)

    rows = []
    for mode in ("single", "anchor", "iterative", "full"):
        for case in cases:
            start = perf_counter()
            trace = run_par2(
                case["query"], retrieve, complete, mode=mode, frontier_limit=5
            )
            elapsed = (perf_counter() - start) * 1000
            docs = [hit.chunk.doc_id for hit in trace.hits]
            rows.append(
                dict(
                    id=case["id"],
                    track=case["track"],
                    mode=mode,
                    backend=backend,
                    model=args.model,
                    documents=docs,
                    queries=trace.queries,
                    complete=set(case["evidence"]) <= set(docs)
                    if case["evidence"]
                    else None,
                    controller_calls=trace.controller_calls,
                    stop_reason=trace.stop_reason,
                    ms=elapsed,
                )
            )
    suffix = "_expanded" if args.suite == "expanded" else ""
    save(f"par2_{backend}{suffix}.jsonl", rows)
    for mode in ("single", "anchor", "iterative", "full"):
        subset = [r for r in rows if r["mode"] == mode]
        answerable = [r for r in subset if r["complete"] is not None]
        unsupported = [r for r in subset if r["complete"] is None]
        print(
            mode,
            "all_answerable",
            f"{sum(r['complete'] for r in answerable)}/{len(answerable)}",
            "unsupported_marked_sufficient",
            f"{sum(r['stop_reason'] == 'sufficient' for r in unsupported)}/{len(unsupported)}"
            if mode != "single"
            else "N/A",
        )
        print(
            mode,
            {
                track: sum(r["complete"] is True for r in subset if r["track"] == track)
                for track in ("bridge", "direct", "parallel")
            },
            "mean_retrieval_calls",
            round(mean(len(r["queries"]) for r in subset), 2),
            "mean_controller_calls",
            round(mean(r["controller_calls"] for r in subset), 2),
        )


if __name__ == "__main__":
    main()
