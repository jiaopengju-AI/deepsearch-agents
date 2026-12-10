"""Evaluate actual retrieval and a diagnostic probe on a frozen synthetic corpus."""

import os
import re
from collections import Counter
from statistics import mean

from common import REPO, RESULTS, read, save

from challenge_fixture import build_fixture

from app.config import get_settings
from app.rag.adaptive import search_with_evidence_check
from app.rag.embedders.local_bge import LocalBGEEmbedder
from app.rag.index.manager import build_index
from app.rag.pipeline import RagPipeline


def audit_existing():
    cases = read("retrieval_cases.jsonl")
    assert len({case["id"] for case in cases}) == len(cases)
    assert len({case["query"].strip() for case in cases}) == len(cases)
    assert all(case["evidence_groups"] for case in cases)
    import json

    chunk_file = REPO / "data/index_local/chunks.jsonl"
    metadata = (
        json.loads(line)["metadata"]
        for line in chunk_file.read_text(encoding="utf-8").splitlines()
    )
    indexed_pages = {(meta.get("title"), meta.get("page")) for meta in metadata}
    frequency = Counter(
        (group["title"], page)
        for case in cases
        for group in case["evidence_groups"]
        for page in group["pages"]
    )
    missing = sorted(frequency.keys() - indexed_pages)
    print("existing:", dict(Counter(c["track"] for c in cases)))
    print(
        "labelled_pages:",
        len(frequency),
        "reused_pages:",
        sum(n > 1 for n in frequency.values()),
        "unindexed_pages:",
        missing,
    )


def main():
    os.environ.update(
        RAG_BM25_WEIGHT="1",
        RAG_DENSE_WEIGHT="1",
        RAG_ENABLE_QUERY_REWRITE="false",
        RAG_ENABLE_LLM_RERANK="false",
    )
    get_settings.cache_clear()
    settings = get_settings()
    chunks, cases = build_fixture()
    assert len(chunks) == 72 and len(cases) == 24
    corpus_ids = {c.doc_id for c in chunks}
    assert len(corpus_ids) == len(chunks)
    assert len({c["query"] for c in cases}) == len(cases)
    assert all(set(case["evidence"]) <= corpus_ids for case in cases)
    assert all(
        case["bridge_key"] not in case["query"]
        for case in cases
        if case["track"] == "bridge"
    )
    embedder = LocalBGEEmbedder(settings.local_embedding_dir)
    index_dir = RESULTS / "challenge_index"
    build_index(chunks, embedder, index_dir, version="v2", chunker="fixture")
    pipeline = RagPipeline(index_dir, version="v2", embedder=embedder, rerank=False)

    def retrieve(query):
        return pipeline.search(query, top_k=20, candidate_k=20)

    save("challenge_cases.jsonl", cases)
    save("challenge_corpus.jsonl", [c.to_dict() for c in chunks])
    rows = []
    for case in cases:
        wanted = set(case["evidence"])
        query = case["query"]
        first_hits = retrieve(query)
        first_pool = {hit.chunk.doc_id for hit in first_hits}
        for mode in ("single", "fixed", "adaptive"):
            trace = search_with_evidence_check(query, retrieve, mode=mode)
            docs = [hit.chunk.doc_id for hit in trace.hits]
            rows.append(
                dict(
                    id=case["id"],
                    track=case["track"],
                    mode=mode,
                    documents=docs,
                    complete=wanted <= set(docs) if wanted else None,
                    first_pool_complete=wanted <= first_pool if wanted else None,
                    deprecated_hits=sum(doc.endswith("-已废止条款") for doc in docs),
                    calls=len(trace.queries),
                    queries=trace.queries,
                )
            )
        if case["track"] == "bridge":
            baseline = rows[-3]
            # Fixture-specific positive control. It reads the retrieved text, not labels.
            extracted = next(
                (
                    m.group(1)
                    for hit in first_hits[:5]
                    if (m := re.search(r"现行编号为 ([A-Z]+-[0-9]+)", hit.chunk.text))
                ),
                None,
            )
            followup = retrieve(f"生效审批附件 {extracted}") if extracted else []
            available = set(baseline["documents"])
            novel = next(
                (
                    hit.chunk.doc_id
                    for hit in followup
                    if hit.chunk.doc_id not in available
                ),
                None,
            )
            combined = (
                baseline["documents"]
                if novel is None
                else [*baseline["documents"][:4], novel]
            )
            baseline.update(
                extracted_key=extracted,
                positive_control_docs=combined,
                positive_control_complete=wanted <= set(combined),
            )
            origin, target = case["evidence"]
            base = rows[-3]["documents"]
            hint = f"生效审批附件 {case['bridge_key']} {case['field']}"
            probe = [hit.chunk.doc_id for hit in retrieve(hint)]
            rows[-3].update(
                anchor_in_top5=origin in base,
                target_in_top5=target in base,
                target_in_hinted_top5=target in probe[:5],
                target_in_hinted_top20=target in probe,
            )
    save("challenge_results.jsonl", rows)
    for track in ("bridge", "direct", "parallel", "insufficient"):
        for mode in ("single", "fixed", "adaptive"):
            group = [r for r in rows if (r["track"], r["mode"]) == (track, mode)]
            print(
                track,
                mode,
                len(group),
                "complete",
                sum(r["complete"] is True for r in group)
                if track != "insufficient"
                else "N/A",
                "calls",
                round(mean(r["calls"] for r in group), 2),
                "deprecated_hits",
                sum(r["deprecated_hits"] for r in group),
            )
    bridge = [r for r in rows if r["track"] == "bridge" and r["mode"] == "single"]
    for key in (
        "positive_control_complete",
        "anchor_in_top5",
        "target_in_top5",
        "first_pool_complete",
        "target_in_hinted_top5",
        "target_in_hinted_top20",
    ):
        print(key, sum(r[key] for r in bridge), "/", len(bridge))
    audit_existing()


if __name__ == "__main__":
    main()
