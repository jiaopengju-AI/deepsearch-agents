"""搜索 provider 接口。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class SearchResult:
    title: str
    url: str
    content: str
    score: float = 0.0
    source: str = ""

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "url": self.url,
            "content": self.content,
            "score": self.score,
            "source": self.source,
        }


class SearchProvider(Protocol):
    name: str

    def search(
        self,
        query: str,
        *,
        topic: str = "general",
        max_results: int = 5,
        include_raw_content: bool = False,
    ) -> list[SearchResult]: ...
