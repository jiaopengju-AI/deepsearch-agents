from app.agent.memory.extractor import is_low_quality
from app.agent.memory.manager import MemoryManager
from app.agent.memory.retriever import MemoryRetriever
from app.agent.memory.schemas import MemoryCandidate, MemoryQuery, MemoryType
from app.agent.memory.store import InMemoryMemoryStore, SQLiteMemoryStore


class FakeExtractor:
    def __init__(self, items):
        self.items = items

    def extract(self, **kwargs):
        return self.items


def _manager(items):
    store = InMemoryMemoryStore()
    return MemoryManager(store=store, extractor=FakeExtractor(items)), store


def test_exact_dedup():
    manager, store = _manager(
        [MemoryCandidate(type=MemoryType.PROFILE, content="偏好表格输出", confidence=0.8)]
    )
    manager.write_from_task("u1", "t1", task_query="q", final_answer="a")
    manager.write_from_task("u1", "t2", task_query="q", final_answer="a")
    assert len(store.list("u1")) == 1
    assert store.list("u1")[0].metadata["dedup_hits"] == 1


def test_profile_change_supersedes():
    manager, store = _manager(
        [MemoryCandidate(type=MemoryType.PROFILE, content="用户偏好表格形式的输出", confidence=0.9)]
    )
    manager.write_from_task("u1", "t1", task_query="以后报告都用表格", final_answer="a")
    manager.extractor = FakeExtractor(
        [MemoryCandidate(type=MemoryType.PROFILE, content="用户现在偏好纯文本输出，不再用表格", confidence=0.9)]
    )
    manager.write_from_task("u1", "t2", task_query="以后改成纯文本，不再用表格", final_answer="a")
    active = store.list("u1")
    assert len(active) == 1
    assert "纯文本" in active[0].content
    all_items = store.list("u1", include_superseded=True)
    assert any(item.superseded_by for item in all_items)


def test_unrelated_query_does_not_inject_memory():
    manager, store = _manager(
        [MemoryCandidate(type=MemoryType.EPISODIC, content="布洛芬当前库存2000盒", confidence=0.8)]
    )
    manager.write_from_task("u1", "t1", task_query="库存", final_answer="2000")
    hits = MemoryRetriever(store).retrieve(MemoryQuery(user_id="u1", query="今天天气"))
    assert hits == []


def test_relevant_query_retrieves_memory():
    manager, store = _manager(
        [MemoryCandidate(type=MemoryType.SEMANTIC, content="公司使用 MySQL 8.0 数据库", confidence=0.8)]
    )
    manager.write_from_task("u1", "t1", task_query="q", final_answer="a")
    hits = MemoryRetriever(store).retrieve(MemoryQuery(user_id="u1", query="公司数据库版本"))
    assert hits
    assert "MySQL" in hits[0][0].content


def test_low_quality_meta_memory_filtered():
    assert is_low_quality("用户使用某种记忆系统(标记为[M2])来存储信息")
    assert is_low_quality("回答问题时需要引用记忆中的信息")
    assert is_low_quality("用户希望系统根据之前的偏好来回答问题")
    assert not is_low_quality("用户偏好简洁的数字回答")


def test_one_off_instruction_not_stored_as_profile():
    manager, store = _manager(
        [MemoryCandidate(type=MemoryType.PROFILE, content="用户偏好简洁的数字回答", confidence=0.9)]
    )
    manager.write_from_task(
        "u1", "t1", task_query="数据库里有多少种药品？只回答数字。", final_answer="50"
    )
    assert all(item.type != MemoryType.PROFILE for item in store.list("u1"))


def test_explicit_long_term_preference_is_stored():
    manager, store = _manager(
        [MemoryCandidate(type=MemoryType.PROFILE, content="用户偏好表格形式的报告", confidence=0.9)]
    )
    manager.write_from_task(
        "u1", "t1", task_query="以后报告都用表格展示", final_answer="好的"
    )
    assert any(item.type == MemoryType.PROFILE for item in store.list("u1"))


def test_episodic_similar_memories_merge():
    manager, store = _manager(
        [MemoryCandidate(type=MemoryType.EPISODIC, content="用户询问了数据库中的药品种类数量，结论是50种药品", confidence=0.8)]
    )
    manager.write_from_task("u1", "t1", task_query="q", final_answer="a")
    manager.extractor = FakeExtractor(
        [MemoryCandidate(type=MemoryType.EPISODIC, content="用户查询了数据库中的药品数量", confidence=0.8)]
    )
    manager.write_from_task("u1", "t2", task_query="q", final_answer="a")
    assert len(store.list("u1")) == 1


def test_temporary_override_remains_history_after_reopening_sqlite(tmp_path):
    db = tmp_path / "memory.sqlite"
    manager = MemoryManager(
        SQLiteMemoryStore(db),
        FakeExtractor([MemoryCandidate(type=MemoryType.PROFILE, content="周报使用要点清单")]),
    )
    manager.write_from_task("u", "default", task_query="以后周报用要点清单", final_answer="好")
    manager.extractor = FakeExtractor(
        [MemoryCandidate(type=MemoryType.SEMANTIC, content="周报一律用对照表")]
    )
    stored = manager.write_from_task(
        "u", "prior", task_query="这次周报改为对照表", final_answer="好"
    )
    assert stored[0].type == MemoryType.EPISODIC
    manager.close()

    manager = MemoryManager(SQLiteMemoryStore(db), FakeExtractor([]))
    try:
        defaults = manager.read_for_task("u", "周报长期默认格式")
        assert "要点清单" in defaults
        assert "对照表" not in defaults
        history = manager.read_for_task("u", "上次周报用了什么")
        assert "[仅历史]" in history and "对照表" in history
    finally:
        manager.close()


def test_legacy_temporary_summary_is_hidden_from_ordinary_task():
    manager, store = _manager([])
    original = "仅本次直播回顾使用对照表"
    old = manager._new_item(
        "u",
        "legacy",
        MemoryCandidate(type=MemoryType.EPISODIC, content=f"任务：{original}；产出：无"),
    )
    store.add(old)
    assert manager.read_for_task("u", "处理直播回顾") == ""
    assert "[仅历史]" in manager.read_for_task("u", "上次直播回顾用了什么")
