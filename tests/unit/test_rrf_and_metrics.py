from app.rag.retrievers.hybrid import reciprocal_rank_fusion
from app.rag.types import Chunk
from evals.metrics.retrieval import ndcg_at_k, recall_at_k


def _chunk(i):
    return Chunk(chunk_id=f"c{i}", doc_id="d", text=f"text {i}")


def test_weighted_rrf_prefers_original_query():
    # 原 query 把 c1 排第一，改写 query 把 c2 排第一
    list_a = [(_chunk(1), 10.0), (_chunk(2), 9.0)]
    list_b = [(_chunk(2), 10.0), (_chunk(1), 9.0)]
    equal = reciprocal_rank_fusion(
        [list_a, list_b], retriever_names=["a", "b"], top_k=2
    )
    weighted = reciprocal_rank_fusion(
        [list_a, list_b], retriever_names=["a", "b"], top_k=2, weights=[3.0, 1.0]
    )
    assert equal[0].chunk.chunk_id == "c1"
    assert weighted[0].chunk.chunk_id == "c1"
    assert weighted[0].score > weighted[1].score


def test_ndcg_bounded_and_recall():
    gold = [{"title": "doc", "pages": [1]}]
    hits = [
        {"title": "doc", "page": 1},
        {"title": "doc", "page": 2},
    ]
    assert recall_at_k(hits, gold, 5) == 1.0
    assert 0.0 <= ndcg_at_k(hits, gold, 5) <= 1.0


def test_recall_zero_when_missed():
    gold = [{"title": "doc", "pages": [9]}]
    hits = [{"title": "doc", "page": 1}]
    assert recall_at_k(hits, gold, 5) == 0.0
