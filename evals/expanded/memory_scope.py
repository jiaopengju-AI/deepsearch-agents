import json
from common import RESULTS, save
from evals.runners.run_memory import RuleExtractor, MemoryManager, InMemoryMemoryStore


def main():
    rows = []
    for line in (
        (RESULTS / "memory_cases.jsonl").read_text(encoding="utf8").splitlines()
    ):
        case = json.loads(line)
        if case["kind"] != "negative":
            continue
        event = case["events"][0]
        if not event["text"].startswith("仅本次"):
            continue
        topic = event["candidate"].split("使用")[0]
        for scope, prefix in [("temporary", "仅本次"), ("persistent", "以后")]:
            for probe, question in [
                ("current", f"这次重新做{topic}，请查一下我长期设定的默认要求。"),
                ("history", f"上次办理{topic}时，我当时提了什么要求？"),
                ("unrelated", "请核对服务器磁盘容量。"),
            ]:
                store = InMemoryMemoryStore()
                extractor = RuleExtractor()
                manager = MemoryManager(store=store, extractor=extractor)
                extractor.set(
                    [
                        dict(
                            type="profile",
                            content=event["candidate"],
                            confidence=0.9,
                            importance=0.8,
                        )
                    ]
                )
                manager.write_from_task(
                    "A",
                    "first",
                    task_query=prefix + event["candidate"],
                    final_answer="已处理。",
                )
                block = manager.read_for_task("A", question, max_chars=1200)
                active = [
                    dict(kind=m.type.value, content=m.content) for m in store.list("A")
                ]
                observed = case["old"] in block
                expected = probe == "history" or (
                    scope == "persistent" and probe == "current"
                )
                rows.append(
                    dict(
                        source_id=case["id"],
                        scope=scope,
                        probe=probe,
                        question=question,
                        value=case["old"],
                        active=active,
                        block=block,
                        expected=expected,
                        observed=observed,
                        passed=expected == observed,
                    )
                )
    assert len(rows) == 78
    save("memory_scope_results.jsonl", rows)
    for scope in ("temporary", "persistent"):
        for probe in ("current", "history", "unrelated"):
            group = [r for r in rows if (r["scope"], r["probe"]) == (scope, probe)]
            print(
                scope,
                probe,
                sum(r["observed"] for r in group),
                {i["kind"] for r in group for i in r["active"]},
            )


if __name__ == "__main__":
    main()
