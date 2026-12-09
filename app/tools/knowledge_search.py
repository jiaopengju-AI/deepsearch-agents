"""
本地知识库检索工具（v2）。

这是“从调 RAGFlow API”转向“自己实现 RAG”的关键入口：
- 工具只负责检索，不负责生成；
- 返回结果带 citation_id、文档名、页码、章节；
- 主智能体/知识库子智能体必须基于返回片段回答，并保留引用。

旧版 `app/tools/ragflow_tools.py` 保留为可选后端；本工具默认走本地索引，
因此不需要 RAGFlow 服务也能跑。
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from app.api.monitor import monitor
from app.config import get_settings


def _dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def _load_index_meta() -> dict:
    settings = get_settings()
    meta_path = settings.rag_index_dir / "meta.json"
    docs_path = settings.rag_index_dir / "documents.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"本地 RAG 索引不存在：{meta_path}。"
            "请先运行：uv run python -m app.rag.ingest"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if docs_path.exists():
        meta["documents"] = json.loads(docs_path.read_text(encoding="utf-8"))
    return meta


@tool
def list_knowledge_documents() -> str:
    """
    列出本地知识库中有哪些文档、切片版本、embedding 后端和文档规模。

    在回答“知识库里有什么/能不能查到某主题”之前，先调用本工具确认范围。
    返回 JSON：{"ok": true, "meta": {...}, "documents": [...]}
    """
    monitor.report_tool(tool_name="知识库文档列表工具：list_knowledge_documents", args={})
    try:
        meta = _load_index_meta()
        return _dump({"ok": True, **meta})
    except FileNotFoundError as exc:
        return _dump({"ok": False, "error_code": "INDEX_NOT_FOUND", "message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        return _dump({"ok": False, "error_code": "INDEX_ERROR", "message": str(exc)})


@tool
def search_knowledge_base(
    query: str,
    top_k: int = 5,
    doc_filter: str = "",
) -> str:
    """
    在本地知识库中做混合检索（BM25 + embedding + RRF + rerank）。

    参数：
    - query：自然语言问题或关键词；复杂问题建议拆成 2-3 个角度分别检索。
    - top_k：返回片段数，默认 5；一般 3-8。
    - doc_filter：可选，按文档名/路径过滤，例如“电商行业”。

    返回 JSON：
    {"ok": true, "results": [{"citation_id": "S1", "title": ..., "page": ...,
      "section": ..., "text": ..., "score": ...}], "context": "带 [S1] 的上下文"}

    使用要求：
    - 最终回答必须用 [S1]/[S2] 标注来源；
    - 如果 results 为空或证据不足，明确说“知识库中没有足够依据”，不要编造。
    """
    monitor.report_tool(
        tool_name="本地知识库检索工具：search_knowledge_base",
        args={"query": query, "top_k": top_k, "doc_filter": doc_filter},
    )
    try:
        # 延迟导入：避免没建索引时 import 就失败
        from app.rag.pipeline import get_pipeline

        pipeline = get_pipeline()
        payload = pipeline.search_payload(
            query,
            top_k=top_k,
            doc_filter=doc_filter,
        )
        if not payload["results"]:
            return _dump(
                {
                    "ok": True,
                    "results": [],
                    "context": "",
                    "note": "没有召回结果；请换关键词、换角度，或说明知识库无依据。",
                }
            )
        return _dump({"ok": True, **payload})
    except FileNotFoundError as exc:
        return _dump({"ok": False, "error_code": "INDEX_NOT_FOUND", "message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        return _dump({"ok": False, "error_code": "RETRIEVAL_ERROR", "message": str(exc)})


if __name__ == "__main__":
    print(list_knowledge_documents.invoke({}))
    print(search_knowledge_base.invoke({"query": "2026 年电商 AI 应用趋势", "top_k": 3}))
