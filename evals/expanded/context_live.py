"""Score real-model continuation on synthetic cases and export report answers for review."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from app.agent.context.strategies.v4_evidence import EvidenceContextStrategy
from evals.expanded.context_continuation import (
    REPO,
    cases,
    evidence_complete,
    trajectory,
)


def score(case, response):
    text = response.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        answer = json.loads(text)
        if not isinstance(answer, dict) or not isinstance(answer.get("quotes"), list):
            raise ValueError("invalid response shape")
    except (json.JSONDecodeError, ValueError):
        return {
            "status": "invalid_response",
            "joint_correct": False if case.expected else None,
        }

    quotes = " ".join(str(quote) for quote in answer["quotes"])
    citation = all(gold in quotes for gold in case.required)
    if case.expected is None:
        return {
            "status": "review_required",
            "citation_probe": citation,
            "joint_correct": None,
        }
    if case.state == "insufficient":
        correct = answer.get("status") == "insufficient"
    else:
        body = str(answer.get("answer", ""))
        correct = answer.get("status") == "answerable" and all(
            fact in body for fact in case.expected.split("；")
        )
    return {
        "status": "scored",
        "answer_correct": correct,
        "citation_correct": citation,
        "joint_correct": correct and citation,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=REPO / "data" / "index_local")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=450)
    parser.add_argument("--per-stratum", type=int, default=1)
    parser.add_argument("--include-reports", action="store_true")
    args = parser.parse_args()
    load_dotenv(REPO / ".env")
    model = ChatOpenAI(
        model=os.environ["LLM_QWEN_MAX"],
        timeout=20,
        max_retries=0,
        temperature=0,
        max_tokens=512,
    )
    seen = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="\n") as out:
        for case in cases(args.index):
            if case.split != "holdout" or (
                case.track == "report" and not args.include_reports
            ):
                continue
            stratum = case.track, case.state
            if seen[stratum] >= args.per_stratum:
                continue
            seen[stratum] += 1
            messages = trajectory(case)
            messages[0] = messages[0].model_copy(
                update={
                    "content": messages[0].content
                    + (
                        " 只输出 JSON，包含 status（answerable/insufficient）、answer 和 quotes 数组。"
                        "quotes 逐字摘录支撑判断的原文，并附可用的文档页码。"
                    ),
                }
            )
            for recover in (False, True):
                result = EvidenceContextStrategy(recover=recover).compress(
                    messages,
                    max_tokens=args.budget,
                    max_tool_tokens=200,
                    thread_id=case.id,
                )
                try:
                    answer = model.invoke(result.messages)
                except Exception as error:
                    row = {
                        "id": case.id,
                        "recover": recover,
                        "status": "provider_error",
                        "error": type(error).__name__,
                    }
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    raise SystemExit(
                        f"Model continuation failed: {type(error).__name__}"
                    ) from None
                row = {
                    "id": case.id,
                    "track": case.track,
                    "recover": recover,
                    "evidence_complete": evidence_complete(case, result.messages),
                    "response": answer.text,
                    "usage": answer.usage_metadata,
                    **score(case, answer.text),
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
