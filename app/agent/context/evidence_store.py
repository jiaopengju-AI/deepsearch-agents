"""
上下文证据存储：把被裁剪/被压缩的完整内容落盘。

为什么需要
----------
压缩会丢信息。如果只截断，模型之后无法恢复；如果只摘要，原文也没了。
这里把完整工具输出存到 `data/context/{thread_id}/`，在消息里留下 handle，
需要时可以再用工具或人工回读。

这也是 v3“分层上下文”的基础：工作上下文只放摘要/证据表，原文按需回读。
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from app.config import PROJECT_ROOT, get_settings

_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class EvidenceStore:
    def __init__(self, root: str | Path | None = None):
        settings = get_settings()
        self.root = Path(root or (settings.data_dir / "context"))
        self.root.mkdir(parents=True, exist_ok=True)

    def _thread_dir(self, thread_id: str) -> Path:
        safe = _SAFE_RE.sub("_", thread_id or "default")
        path = self.root / safe
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save(self, thread_id: str, content: str, label: str = "tool_output") -> str:
        """保存完整内容，返回可回读的路径（写进消息里给模型看）。"""
        file_id = f"{label}_{uuid.uuid4().hex[:8]}.txt"
        path = self._thread_dir(thread_id) / file_id
        path.write_text(content, encoding="utf-8")
        try:
            return path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return str(path)

    def load(self, relative_path: str) -> str:
        path = Path(relative_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path = path.resolve()
        # 只允许读取 data/context 下内容
        root = self.root.resolve()
        if not path.is_relative_to(root):
            raise ValueError("拒绝读取 context 目录之外的文件")
        return path.read_text(encoding="utf-8")
