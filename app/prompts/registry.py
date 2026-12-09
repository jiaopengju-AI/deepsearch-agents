"""
Prompt 注册表。

为什么要版本化
--------------
Prompt 不是“写完就完”的文本，而是需要 A/B、消融、回归的代码资产。
这里把 prompt 拆成：
- app/prompts/main/v2.yml
- app/prompts/subagents/{network,db,rag}_v2.yml

v1 仍然读取原来的 app/prompt/prompts.yml，保证旧版本可复现。
v3 暂时回退到 v2（后续再补契约化版本）。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from app.config import PROJECT_ROOT, get_settings

PROMPTS_DIR = PROJECT_ROOT / "app" / "prompts"
LEGACY_PROMPT_FILE = PROJECT_ROOT / "app" / "prompt" / "prompts.yml"


@dataclass
class PromptSet:
    version: str
    main_system_prompt: str
    sub_agents: dict[str, dict[str, Any]]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_v1() -> PromptSet:
    data = _load_yaml(LEGACY_PROMPT_FILE)
    sub = data.get("sub_agents", {})
    return PromptSet(
        version="v1",
        main_system_prompt=data.get("main_agent", {}).get("system_prompt", ""),
        sub_agents={
            "network": sub.get("tavily", {}),
            "db": sub.get("db", {}),
            "rag": sub.get("ragflow", {}),
        },
    )


def _load_v2_or_v3(version: str) -> PromptSet:
    # v3 暂时复用 v2 的结构；后续在 v3 文件中加入输出契约/注入防御
    effective = version if version in {"v2", "v3"} else "v2"
    main_path = PROMPTS_DIR / "main" / f"{effective}.yml"
    if not main_path.exists():
        main_path = PROMPTS_DIR / "main" / "v2.yml"
        effective = "v2"

    main = _load_yaml(main_path)
    sub_agents: dict[str, dict[str, Any]] = {}
    for key in ("network", "db", "rag"):
        path = PROMPTS_DIR / "subagents" / f"{key}_{effective}.yml"
        if not path.exists():
            path = PROMPTS_DIR / "subagents" / f"{key}_v2.yml"
        sub_agents[key] = _load_yaml(path)

    return PromptSet(
        version=effective,
        main_system_prompt=main.get("system_prompt", ""),
        sub_agents=sub_agents,
    )


@lru_cache(maxsize=4)
def get_prompt_set(version: str | None = None) -> PromptSet:
    version = (version or get_settings().prompt_version).lower()
    if version == "v1":
        return _load_v1()
    return _load_v2_or_v3(version)
