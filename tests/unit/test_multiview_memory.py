import numpy as np

from app.agent.memory import factory, manager
from app.agent.memory.multi_view import MultiViewMemoryRetriever
from app.agent.memory.schemas import MemoryItem, MemoryQuery, MemoryType
from app.agent.memory.store import InMemoryMemoryStore
from app.config import Settings
from app.rag.embedders import local_bge


class RecordingEmbedder:
    def __init__(self):
        self.texts = []

    def embed(self, texts):
        self.texts.extend(texts)
        return np.array([[1.0] for _ in texts])

    def embed_query(self, _query):
        return np.array([1.0])


def test_multiview_filters_before_encoding_and_deduplicates_union():
    store = InMemoryMemoryStore()
    for memory_id, text in [
        ("primary", "XP-31 采购校验"),
        ("semantic", "进货对账"),
        ("temporary", "XP-31 临时记录"),
        ("foreign", "XP-31 别人的记录"),
        ("superseded", "XP-31 停用项"),
    ]:
        store.add(
            MemoryItem(
                id=memory_id,
                content=text,
                normalized=text,
                type=MemoryType.EPISODIC
                if memory_id == "temporary"
                else MemoryType.SEMANTIC,
                user_id="B" if memory_id == "foreign" else "A",
                metadata={"scope": "temporary"} if memory_id == "temporary" else {},
                superseded_by="primary" if memory_id == "superseded" else None,
            )
        )
    embedder = RecordingEmbedder()
    retriever = MultiViewMemoryRetriever(store, embedder)
    hits = retriever.retrieve(MemoryQuery(user_id="A", query="XP-31", top_k=2))

    assert embedder.texts == ["XP-31 采购校验", "进货对账"]
    assert [item.id for item, _ in hits] == ["primary", "semantic"]


def test_v4_is_selectable_without_changing_v3(monkeypatch):
    settings = Settings(memory_strategy="v4")
    monkeypatch.setattr(factory, "get_settings", lambda: settings)
    monkeypatch.setattr(manager, "SQLiteMemoryStore", InMemoryMemoryStore)
    monkeypatch.setattr(local_bge, "LocalBGEEmbedder", lambda path: RecordingEmbedder())
    factory.get_memory_strategy.cache_clear()
    try:
        v3 = factory.get_memory_strategy("v3")
        selected = factory.get_memory_strategy()
        assert v3.name == "v3_long_term"
        assert not isinstance(v3.manager.retriever, MultiViewMemoryRetriever)
        assert selected.name == "v4_semantic"
        assert selected.manager.retriever.view == "dense"
    finally:
        factory.get_memory_strategy.cache_clear()
