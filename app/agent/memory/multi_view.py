"""Fixed-depth adaptation of SimpleMem's multi-view retrieval."""

from __future__ import annotations

import re
from itertools import zip_longest
from typing import Literal

from rank_bm25 import BM25Okapi

from app.agent.memory.retriever import MemoryRetriever
from app.agent.memory.schemas import MemoryItem, MemoryQuery
from app.agent.memory.store import MemoryStore
from app.rag.embedders.local_bge import LocalBGEEmbedder
from app.rag.index.tokenize import tokenize

RetrievalView = Literal["bm25", "dense", "multi_view", "gated_multi_view", "routed"]
MIN_COSINE = 0.50
LEXICAL_MIN_COSINE = 0.40
_REFERENCE_ID = re.compile(r"(?<![a-z0-9_-])[a-z][a-z0-9_]*-[0-9]+(?![a-z0-9_-])")


class MultiViewMemoryRetriever(MemoryRetriever):
    def __init__(
        self,
        store: MemoryStore,
        embedder: LocalBGEEmbedder,
        *,
        view: RetrievalView = "multi_view",
        min_cosine: float = MIN_COSINE,
        lexical_min_cosine: float = LEXICAL_MIN_COSINE,
    ):
        super().__init__(store)
        self.embedder = embedder
        self.view = view
        self.min_cosine = min_cosine
        self.lexical_min_cosine = lexical_min_cosine

    def retrieve(self, query: MemoryQuery) -> list[tuple[MemoryItem, float]]:
        if not query.query.strip():
            return super().retrieve(query)
        eligible = self.eligible_items(query)
        if not eligible:
            return []
        # A stable tie break avoids using wall-clock write timestamps for tied scores.
        items = sorted(eligible, key=lambda item: (item.normalized, item.thread_id))
        if self.view == "routed":
            requested = set(_REFERENCE_ID.findall(query.query.lower()))
            if requested:
                matched = [
                    (
                        item,
                        float(
                            len(
                                requested.intersection(
                                    _REFERENCE_ID.findall(item.content.lower())
                                )
                            )
                        ),
                    )
                    for item in items
                ]
                exact = [hit for hit in matched if hit[1] > 0]
                return sorted(exact, key=lambda hit: hit[1], reverse=True)[
                    : query.top_k
                ]
        lexical = (
            self._bm25(items, query) if self.view not in ("dense", "routed") else []
        )
        semantic = []
        if self.view != "bm25":
            dense = self._dense_scores(items, query)
            semantic = [hit for hit in dense if hit[1] >= self.min_cosine][
                : query.top_k
            ]
            if self.view == "gated_multi_view":
                allowed = {
                    item.id for item, score in dense if score >= self.lexical_min_cosine
                }
                lexical = [hit for hit in lexical if hit[0].id in allowed]
        # Merge the two views by memory identity. Interleave to fit a single
        # injection budget without trying to compare BM25 and cosine scores.
        merged = {}
        for pair in zip_longest(lexical, semantic):
            for hit in pair:
                if hit is not None:
                    merged.setdefault(hit[0].id, hit)
        return list(merged.values())[: query.top_k]

    @staticmethod
    def _bm25(
        items: list[MemoryItem], query: MemoryQuery
    ) -> list[tuple[MemoryItem, float]]:
        tokens = tokenize(query.query)
        corpus = [tokenize(item.content) for item in items]
        if not tokens or not any(corpus):
            return []
        scores = BM25Okapi(corpus).get_scores(tokens)
        words = set(tokens)
        # BM25Okapi can return zero or negative IDF on tiny corpora.
        # Require a shared term and use the score only to order matching items.
        hits = [
            (item, float(score))
            for item, terms, score in zip(items, corpus, scores, strict=True)
            if words.intersection(terms)
        ]
        return sorted(hits, key=lambda hit: hit[1], reverse=True)[: query.top_k]

    def _dense_scores(
        self, items: list[MemoryItem], query: MemoryQuery
    ) -> list[tuple[MemoryItem, float]]:
        vectors = self.embedder.embed([item.content for item in items])
        scores = vectors @ self.embedder.embed_query(query.query)
        hits = [(item, float(score)) for item, score in zip(items, scores, strict=True)]
        return sorted(hits, key=lambda hit: hit[1], reverse=True)
