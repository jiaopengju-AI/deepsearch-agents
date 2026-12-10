from common import save
from evals.runners.run_memory import RuleExtractor, MemoryManager, InMemoryMemoryStore
from app.agent.memory.strategies.v1_session_buffer import SessionBufferStrategy
from app.agent.memory.strategies.v2_episodic_summary import EpisodicSummaryStrategy
from app.agent.memory.strategies.v3_long_term import LongTermMemoryStrategy

domains = "采购 月报 物流 调研 结算 培训 排班 直播 招聘 营销".split()
preferences = [
    ("格式", "对照表", "要点清单"),
    ("币种", "人民币", "美元"),
    ("时间粒度", "按周", "按月"),
    ("来源", "原始公告", "审计附件"),
    ("统计范围", "直营网点", "全部渠道"),
    ("交付方式", "电子邮件", "内部工单"),
]


def main():
    cases = []
    results = []
    for kind, total in [
        ("stable", 30),
        ("negative", 25),
        ("change", 30),
        ("isolation", 20),
        ("delayed", 15),
    ]:
        for i in range(total):
            cid = f"M{len(cases) + 1:03}"
            topic = domains[i % 10]
            field, old, new = preferences[(i // 10 + i) % 6]
            topic += field
            query = f"帮我确认{topic}的约定。"
            content = f"{topic}使用{old}"
            events = []

            def add(user, text, candidate, typ="profile"):
                events.append(dict(user=user, text=text, candidate=candidate, type=typ))

            temporary = kind == "negative" and i % 2 == 0
            add("A", ("仅本次" if temporary else "以后") + content, content)
            if kind == "negative" and not temporary:
                query = "请核对服务器磁盘容量。"
            revoke = kind == "change" and i >= 20
            if kind == "change" and not revoke:
                add("A", f"以后{topic}改为{new}", f"{topic}现在改为{new}")
            if kind == "isolation":
                add("B", f"以后{topic}使用{new}", f"{topic}使用{new}")
            if kind == "delayed":
                for j in range(4):
                    add(
                        "A",
                        f"已归档{domains[(i + j + 1) % 10]}清单第{j + 1}版",
                        f"{domains[(i + j + 1) % 10]}清单版本为{j + 1}",
                        "episodic",
                    )
            cases.append(
                dict(
                    id=cid,
                    kind=kind,
                    events=events,
                    probe=query,
                    old=old,
                    new=new,
                    operation="forget_by_id" if revoke else "conversation",
                )
            )
            for name in ("off", "v1_session", "v2_episodic_rule", "v3_long_rule"):
                extract = RuleExtractor()
                mgr = MemoryManager(store=InMemoryMemoryStore(), extractor=extract)
                strategy = {
                    "v2_episodic_rule": EpisodicSummaryStrategy,
                    "v3_long_rule": LongTermMemoryStrategy,
                }.get(name)
                strategy = (
                    strategy(mgr)
                    if strategy
                    else SessionBufferStrategy(":memory:")
                    if name == "v1_session"
                    else None
                )
                for j, event in enumerate(events):
                    extract.set(
                        [
                            dict(
                                type=event["type"],
                                content=event["candidate"],
                                confidence=0.9,
                                importance=0.8,
                            )
                        ]
                    )
                    if strategy:
                        strategy.write_from_task(
                            event["user"],
                            f"write{j}",
                            task_query=event["text"],
                            final_answer="已处理。",
                        )
                before_forget = False
                if revoke and strategy:
                    items = [
                        item
                        for item in strategy.list_memories("A")
                        if old in item.content
                    ]
                    before_forget = bool(items)
                    for item in items:
                        strategy.forget(item.id)

                def probe(user):
                    return (
                        strategy.read_for_task(user, "new-session", query)
                        if strategy
                        else ""
                    )

                context = probe("A")
                row = dict(
                    id=cid, kind=kind, method=name, chars=len(context), context=context
                )
                if kind in ("stable", "delayed"):
                    row["recall"] = old in context
                if kind == "negative":
                    row["negative_ok"] = old not in context
                if kind == "change":
                    active = (
                        "\n".join(m.content for m in strategy.list_memories("A"))
                        if strategy
                        else ""
                    )
                    if revoke:
                        row["forgot"] = (
                            before_forget and old not in context and old not in active
                        )
                    else:
                        row["updated"] = new in context and old not in context
                    row.update(stale=old in context, stale_active=old in active)
                if kind == "isolation":
                    other = probe("B")
                    row.update(
                        leak=new in context or old in other,
                        own=old in context and new in other,
                        other=other,
                    )
                results.append(row)
                if strategy:
                    strategy.close()
    save("memory_cases.jsonl", cases)
    save("memory_results.jsonl", results)


if __name__ == "__main__":
    main()
