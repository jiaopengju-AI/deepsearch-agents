"""Run an offline memory regression with fixed extractor candidates."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Callable

from common import REPO, RESULTS, read
from evals.runners.run_memory import RuleExtractor
from app.agent.memory.manager import MemoryManager
from app.agent.memory.multi_view import (
    LEXICAL_MIN_COSINE,
    MIN_COSINE,
    MultiViewMemoryRetriever,
    RetrievalView,
)
from app.agent.memory.store import InMemoryMemoryStore
from app.agent.memory.strategies.v2_episodic_summary import EpisodicSummaryStrategy
from app.agent.memory.strategies.v3_long_term import LongTermMemoryStrategy
from app.agent.memory.strategies.v4_semantic import SemanticMemoryStrategy
from app.rag.embedders.local_bge import LocalBGEEmbedder


def replay(
    case,
    strategy_class,
    *,
    view=None,
    embedder=None,
    min_cosine=MIN_COSINE,
    lexical_min_cosine=LEXICAL_MIN_COSINE,
):
    extractor = RuleExtractor()
    store = InMemoryMemoryStore()
    manager = MemoryManager(store, extractor)
    if view == "routed":
        strategy = SemanticMemoryStrategy(manager, embedder, min_cosine=min_cosine)
    else:
        strategy = strategy_class(manager)
    if view in ("bm25", "dense", "multi_view", "gated_multi_view"):
        manager.retriever = MultiViewMemoryRetriever(
            store,
            embedder,
            view=view,
            min_cosine=min_cosine,
            lexical_min_cosine=lexical_min_cosine,
        )
    writes = {}
    revoked = {}
    try:
        for event in case["events"]:
            user = event["user"]
            if "forget" in event:
                target = event["forget"]
                active_ids = {item.id for item in strategy.list_memories(user)}
                matching = active_ids.intersection(writes[target])
                revoked[target] = bool(matching)
                for memory_id in matching:
                    strategy.forget(memory_id)
                continue
            extractor.set(event["candidates"])
            stored = strategy.write_from_task(
                user,
                event["id"],
                task_query=event["text"],
                final_answer=event.get("answer", "已处理。"),
            )
            writes[event["id"]] = [item.id for item in stored]

        probe = case["probe"]
        started = perf_counter()
        injected = strategy.read_for_task(probe["user"], "probe", probe["text"])
        read_ms = (perf_counter() - started) * 1000
        missing = [value for value in case["required"] if value not in injected]
        unexpected = [value for value in case["forbidden"] if value in injected]
        should_be_empty = case.get("expect_empty", False)
        active = [
            {
                "type": item.type.value,
                "content": item.content,
                "metadata": item.metadata,
            }
            for item in strategy.list_memories(probe["user"])
        ]
        return dict(
            id=case["id"],
            kind=case["kind"],
            strategy=strategy.name if view in (None, "routed") else view,
            split=case.get("split", "regression"),
            passed=(
                not missing
                and not unexpected
                and all(revoked.values())
                and not (should_be_empty and injected)
            ),
            missing=missing,
            unexpected=unexpected,
            revoked=revoked,
            expect_empty=should_be_empty,
            active=active,
            injected=injected,
            injected_chars=len(injected),
            read_ms=read_ms,
        )
    finally:
        strategy.close()


def calibrate(dev_cases, embedder, *, lexical_gate=False):
    """Use the development families only. Prefer fewer injected characters on ties."""
    choices = []
    grid = (
        (0.40, 0.45, 0.475, 0.49, 0.50)
        if lexical_gate
        else (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
    )
    for threshold in grid:
        results = [
            replay(
                case,
                LongTermMemoryStrategy,
                view="gated_multi_view" if lexical_gate else "multi_view",
                embedder=embedder,
                min_cosine=MIN_COSINE if lexical_gate else threshold,
                lexical_min_cosine=threshold if lexical_gate else LEXICAL_MIN_COSINE,
            )
            for case in dev_cases
        ]
        passed = sum(row["passed"] for row in results)
        chars = sum(row["injected_chars"] for row in results)
        choices.append(
            dict(
                threshold=threshold,
                passed=passed,
                cases=len(results),
                total_chars=chars,
            )
        )
    selected = max(
        choices, key=lambda row: (row["passed"], -row["total_chars"], row["threshold"])
    )
    return selected["threshold"], choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=RESULTS / "memory_lifecycle.jsonl"
    )
    parser.add_argument("--multi-view", action="store_true")
    parser.add_argument(
        "--confirmation", action="store_true", help="Include the frozen v4 cases"
    )
    sweeps = parser.add_mutually_exclusive_group()
    sweeps.add_argument(
        "--calibrate", type=Path, help="Save a development-only cosine sweep and exit"
    )
    sweeps.add_argument(
        "--calibrate-gate",
        type=Path,
        help="Save a development-only keyword gate sweep and exit",
    )
    parser.add_argument("--min-cosine", type=float, default=MIN_COSINE)
    parser.add_argument(
        "--model-dir", type=Path, default=REPO / "data" / "models" / "bge-small-zh-v1.5"
    )
    args = parser.parse_args()
    if args.confirmation and not args.multi_view:
        parser.error("--confirmation requires --multi-view")
    if not 0.0 <= args.min_cosine <= 1.0:
        parser.error("--min-cosine must be between 0 and 1")
    cases = read("memory_lifecycle_cases.jsonl")
    calibration_path = args.calibrate or args.calibrate_gate
    if calibration_path or args.multi_view:
        embedder = LocalBGEEmbedder(args.model_dir)
        added = read("memory_multiview_cases.jsonl")
        if calibration_path:
            threshold, trials = calibrate(
                [case for case in added if case["split"] == "dev"],
                embedder,
                lexical_gate=args.calibrate_gate is not None,
            )
            calibration_path.parent.mkdir(parents=True, exist_ok=True)
            calibration_path.write_text(
                json.dumps(dict(selected=threshold, trials=trials), indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"Development-selected cosine threshold: {threshold:.2f}")
            return
        cases.extend(added)
        if args.confirmation:
            cases.extend(read("memory_v4_confirmation_cases.jsonl"))
    assert len({case["id"] for case in cases}) == len(cases)
    methods: dict[str, Callable] = {
        EpisodicSummaryStrategy.name: lambda case: replay(
            case, EpisodicSummaryStrategy
        ),
        LongTermMemoryStrategy.name: lambda case: replay(case, LongTermMemoryStrategy),
    }
    if args.multi_view:

        def run_view(case, view: RetrievalView):
            return replay(
                case,
                LongTermMemoryStrategy,
                view=view,
                embedder=embedder,
                min_cosine=args.min_cosine,
            )

        for view in ("bm25", "dense", "multi_view", "gated_multi_view", "routed"):
            name = SemanticMemoryStrategy.name if view == "routed" else view
            methods[name] = lambda case, view=view: run_view(case, view)
    scores = defaultdict(list)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="\n") as output:
        for case in cases:
            for name, evaluate in methods.items():
                result = evaluate(case)
                scores[name, result["split"], case["kind"]].append(result["passed"])
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
    for split in sorted({key[1] for key in scores}):
        print(f"[{split}]")
        for name in methods:
            total = []
            for (method, group, kind), passed in sorted(scores.items()):
                if method == name and group == split:
                    print(f"{name:22} {kind:20} {sum(passed):2}/{len(passed)}")
                    total.extend(passed)
            print(f"{name:22} {'total':20} {sum(total):2}/{len(total)}")


if __name__ == "__main__":
    main()
