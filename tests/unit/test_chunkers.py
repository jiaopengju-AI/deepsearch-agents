from app.rag.chunkers.v1_fixed import FixedChunker
from app.rag.chunkers.v2_structure_aware import StructureAwareChunker
from app.rag.chunkers.v3_parent_child import ParentChildChunker
from app.rag.types import Block, LoadedDocument


def _doc():
    text = "这是一个很长的章节。" * 80
    return LoadedDocument(
        doc_id="doc_test",
        title="测试文档",
        source="test.md",
        blocks=[
            Block(text="## 第一章\n" + text, metadata={"page": 1, "section": "第一章"}),
            Block(text="## 第二章\n" + text, metadata={"page": 2, "section": "第二章"}),
        ],
    )


def test_v1_chunks_have_size_limit():
    chunks = FixedChunker(max_chars=200, overlap_chars=20).chunk(_doc())
    assert chunks
    assert max(len(c.text) for c in chunks) <= 220


def test_v2_merges_short_heading_and_keeps_metadata():
    chunks = StructureAwareChunker(max_chars=300, overlap_chars=30, min_chars=80).chunk(_doc())
    assert chunks
    assert all(c.metadata.get("doc_id") == "doc_test" for c in chunks)
    assert all(c.metadata.get("page") in {1, 2} for c in chunks)


def test_v3_only_indexes_children_and_keeps_parent_text():
    chunks = ParentChildChunker(parent_max_chars=600, child_max_chars=200, child_overlap=20).chunk(_doc())
    assert chunks
    assert all(c.metadata.get("is_parent") is False for c in chunks)
    assert any(c.metadata.get("parent_text") for c in chunks)
    assert all(c.parent_id for c in chunks)
