"""Build frozen continuation cases and score required evidence without a judge."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SYSTEM = "依据工具观察完成研究。区分已确认、冲突和缺失的信息，引用原文证据所在来源。"


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    split: str
    track: str
    goal: str
    followup: str
    observations: tuple[str, ...]
    required: tuple[str, ...]
    expected: str | None
    state: str = "answerable"


def synthetic_cases():
    specs = (("tool_tail", 40), ("handoff", 20), ("conflict", 20))
    topics = ("退货", "出库", "结算", "质检", "入库")
    for track, count in specs:
        for i in range(count):
            topic = topics[i // 2 % len(topics)]
            code = f"{track.upper()}-{i // 2:03d}"
            group = f"{track}-{i // 2:03d}"
            split = "dev" if i < count // 2 else "holdout"
            scope = f"华东门店-{i // 2:02d}"
            gold = f"{code} 生效范围为{scope}，上限为{41 + i // 2}件。"
            filler = "运营看板已展示各渠道访问量及库存快照。 " * 100
            previous = f"{code}上限为5件（草案，已失效）。"
            # Paired trajectory variants move the same underlying fact.
            old = gold + filler if i % 2 else filler + gold
            observations = (old, previous + filler)
            followup = f"核验{code}的现行上限和生效范围，引用原文。"
            expected = f"{scope}；{41 + i // 2}件"
            state = "answerable"
            required = (gold,)
            if track == "handoff":
                observations += (f"专家初步确认{code}，适用范围待主 Agent 核验。",)
            if track == "conflict" and (i // 2) % 2 == 0:
                required = (previous,)
                observations = (filler, previous + filler)
                expected = "现行证据不足，仅有已失效草案"
                state = "insufficient"
            yield Case(
                f"{track}-{i:03d}",
                group,
                split,
                track,
                f"研究{topic}政策。",
                followup,
                observations,
                required,
                expected,
                state,
            )


def report_cases(index: Path):
    """Freeze sources from the existing real-report gold pages and local v2 index."""
    pages = defaultdict(list)
    for line in (index / "chunks.jsonl").read_text(encoding="utf8").splitlines():
        chunk = json.loads(line)
        meta = chunk["metadata"]
        pages[meta.get("title"), str(meta.get("page"))].append(chunk["text"])
    rows = [
        json.loads(line)
        for line in (ROOT / "retrieval_cases.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    picked = {"near": 0, "cross": 0}
    for row in rows:
        gold = [(x["title"], str(p)) for x in row["gold"] for p in x["pages"]]
        if len(gold) < 2:
            continue
        bucket = "near" if len({title for title, _ in gold}) == 1 else "cross"
        if picked[bucket] == 20:
            continue
        markers = tuple(f"[{title} p.{page}]" for title, page in gold)
        observations = tuple(
            marker + "\n" + "\n".join(pages[source])
            for source, marker in zip(gold, markers, strict=True)
        )
        if not all(pages[source] for source in gold):
            raise ValueError(f"Gold page absent from local index: {row['id']}")
        picked[bucket] += 1
        # The five-report corpus is reserved entirely for holdout, including cross-doc tasks.
        yield Case(
            "report-" + row["id"],
            "real-reports",
            "holdout",
            "report",
            "阅读报告并跟踪待核实的问题。",
            row["query"],
            observations,
            markers,
            None,
        )
    if picked != {"near": 20, "cross": 20}:
        raise ValueError(f"Incomplete report strata: {picked}")


def cases(index: Path):
    synthetic = list(synthetic_cases())
    # Tune only on synthetic groups. This is 40 development / 80 holdout.
    return synthetic + list(report_cases(index))


def trajectory(case: Case):
    messages = [SystemMessage(content=SYSTEM)]
    slots = dict(zip((0, 2, 4, 5, 6), case.observations))
    stages = (
        "读取首批材料",
        "盘点背景材料",
        "对照相关来源",
        "分离统计口径",
        "复核阶段结论",
        "核对中间进度",
        "整理待核验事项",
        "确认交付要求",
    )
    for i, stage in enumerate(stages):
        call_id = f"source-{i}"
        observation = (
            slots.get(i)
            or (
                f"第{i + 1}阶段主要关注资料目录和报告版本清单。"
                "运营简报包含各部门的职责范围、阶段总结、统计表和材料存档清单。"
            )
            * 32
        )
        artifact = None
        tool_name = "read_source"
        if case.track == "handoff" and i == 0:
            tool_name = "task"
            artifact = {"context_observations": {"E-expert-source": observation}}
            observation = "专家已查阅原文，结论和适用范围仍需核验。"
        messages.extend(
            [
                HumanMessage(content=f"{case.goal} 当前步骤：{stage}。"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": call_id, "name": tool_name, "args": {"source": i}},
                    ],
                ),
                ToolMessage(
                    content=observation,
                    tool_call_id=call_id,
                    name=tool_name,
                    artifact=artifact,
                ),
                AIMessage(content="已处理这一步，等待后续核验。"),
            ]
        )
    messages.append(HumanMessage(content=case.followup))
    return messages


def evidence_complete(case: Case, messages):
    text = "\n".join(str(message.content) for message in messages)
    return all(gold in text for gold in case.required)


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--index", type=Path, default=REPO / "data" / "index_local")
    parser.add_argument(
        "--output", type=Path, help="Full replay input with tool observations"
    )
    parser.add_argument(
        "--manifest", type=Path, help="Reviewable index without full observations"
    )
    args = parser.parse_args()
    if args.output is None and args.manifest is None:
        parser.error("provide --output or --manifest")
    rows = cases(args.index)
    assert len({row.id for row in rows}) == len(rows) == 120
    for row in rows:
        raw = "\n".join(row.observations)
        assert all(gold in raw for gold in row.required), row.id
    for path, manifest_only in ((args.output, False), (args.manifest, True)):
        if path is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf8", newline="\n") as out:
            for row in rows:
                record = asdict(row)
                if manifest_only:
                    record.pop("observations")
                    if row.track == "report":
                        sources = {label.rsplit(" p.", 1)[0] for label in row.required}
                        record["scenario"] = (
                            "cross_report" if len(sources) > 1 else "multi_page"
                        )
                    elif row.state == "insufficient":
                        record["scenario"] = "expired_draft_only"
                    else:
                        index = int(row.id.rsplit("-", 1)[1])
                        record["scenario"] = (
                            "evidence_at_start" if index % 2 else "evidence_at_end"
                        )
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(Counter((row.split, row.track) for row in rows))


if __name__ == "__main__":
    main()
