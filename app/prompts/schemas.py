"""
结构化输出 schema。

用途：
- 未来的 Prompt v3 可以让模型输出这些结构，而不是自由文本；
- 评测可以直接校验字段，而不是解析 Markdown；
- 面试时可以讲“为什么要结构化输出、怎么校验/重试”。

当前 Agent 仍以自由文本 + 证据表为主；这些 schema 是 v3 的契约基础。
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Citation(BaseModel):
    id: str = Field(description="引用 ID，如 S1")
    source: str = Field(description="文档名/URL/表名")
    page: int | None = Field(default=None, description="页码（可选）")
    section: str | None = Field(default=None, description="章节（可选）")
    quote: str = Field(default="", description="支撑结论的原文片段")


class PlanStep(BaseModel):
    step: int
    action: str
    owner: str = Field(description="network/db/rag/main")
    expected_output: str


class ResearchPlan(BaseModel):
    question: str
    steps: list[PlanStep]
    needed_sources: list[str] = Field(default_factory=list)


class SubagentBrief(BaseModel):
    objective: str
    questions: list[str] = Field(min_length=1, max_length=5)
    constraints: list[str] = Field(default_factory=list)
    output_format: str = "facts + sources"


class ReportSection(BaseModel):
    heading: str
    content: str
    citations: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    title: str
    summary: str
    sections: list[ReportSection]
    citations: list[Citation]
    limitations: list[str] = Field(default_factory=list)
