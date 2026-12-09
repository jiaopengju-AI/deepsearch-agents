"""检索指标：Recall@k、MRR、nDCG@k（二值相关性）。"""

from __future__ import annotations

import math
from typing import Any


def is_relevant(hit: dict, gold: list[dict]) -> bool:
    title = hit.get("title", "")
    page = hit.get("page")
    for item in gold:
        if title != item.get("title"):
            continue
        if page in (item.get("pages") or []):
            return True
    return False


def recall_at_k(hits: list[dict], gold: list[dict], k: int) -> float:
    return 1.0 if any(is_relevant(hit, gold) for hit in hits[:k]) else 0.0


def precision_at_k(hits: list[dict], gold: list[dict], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for hit in hits[:k] if is_relevant(hit, gold)) / k


def reciprocal_rank(hits: list[dict], gold: list[dict], k: int) -> float:
    for rank, hit in enumerate(hits[:k], start=1):
        if is_relevant(hit, gold):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(hits: list[dict], gold: list[dict], k: int) -> float:
    dcg = 0.0
    relevant_hits = 0
    for rank, hit in enumerate(hits[:k], start=1):
        if is_relevant(hit, gold):
            relevant_hits += 1
            dcg += 1.0 / math.log2(rank + 1)

    # 理想排序：把当前 top-k 中所有相关结果都排在最前面。
    # 这样 nDCG 一定落在 [0,1]，也避免“gold 页数多于命中数”导致分母过大。
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, relevant_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_case(hits: list[dict], gold: list[dict], k: int) -> dict[str, Any]:
    return {
        "recall": recall_at_k(hits, gold, k),
        "precision": precision_at_k(hits, gold, k),
        "mrr": reciprocal_rank(hits, gold, k),
        "ndcg": ndcg_at_k(hits, gold, k),
        "first_relevant_rank": next(
            (rank for rank, hit in enumerate(hits[:k], start=1) if is_relevant(hit, gold)),
            None,
        ),
    }


def aggregate(case_results: list[dict[str, Any]]) -> dict[str, float]:
    if not case_results:
        return {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0}
    n = len(case_results)
    return {
        key: sum(float(item[key]) for item in case_results) / n
        for key in ("recall", "precision", "mrr", "ndcg")
    }
