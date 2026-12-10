from app.rag.adaptive import search_with_evidence_check
from app.rag.types import Chunk, RetrievalHit


def hit(page: int, text: str, *, chunk_id: str = "") -> RetrievalHit:
    return RetrievalHit(
        Chunk(chunk_id or str(page), "doc", text, {"page": page}), 1, "test"
    )


def test_supplements_an_uncovered_requirement_without_duplicate_pages():
    question = "对比采购预算与物流时限"
    original = hit(1, "采购预算是二十万元")
    duplicate = hit(1, "采购预算以财务审核为准", chunk_id="duplicate")
    other = hit(2, "人员名单")
    needed = hit(3, "物流时限是两天")
    responses = {question: [original, duplicate, other], "物流时限": [other, needed]}

    result = search_with_evidence_check(question, responses.__getitem__, top_k=2)

    assert result.queries == [question, "物流时限"]
    assert result.hits == [original, needed]
    assert result.promoted


def test_adaptive_stops_when_first_pass_has_both_requirements():
    question = "对比采购预算与物流时限"
    hits = [hit(1, "采购预算"), hit(2, "物流时限")]
    responses = {question: hits}

    result = search_with_evidence_check(question, responses.__getitem__)

    assert result.queries == [question]
    assert result.hits == hits


def test_irrelevant_followup_cannot_displace_existing_evidence():
    question = "对比采购预算与物流时限"
    hits = [hit(1, "采购预算"), hit(2, "抽样数量")]
    responses = {question: hits, "物流时限": [hit(3, "客服电话")]}

    result = search_with_evidence_check(question, responses.__getitem__, top_k=2)

    assert len(result.queries) == 2
    assert result.hits == hits
    assert not result.promoted
