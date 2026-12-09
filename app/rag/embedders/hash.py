"""
离线 hash embedding（feature hashing）。

为什么需要它
------------
智谱 embedding 接口可能限流/不可用；如果 RAG 强依赖它，项目在离线环境就
跑不起来。这个 embedder 用字符 n-gram + 稳定哈希把文本映射到固定维度：
- 完全离线、确定性、无模型下载；
- 对中文专有名词/数字/关键词有不错的词面匹配能力；
- 不是语义模型，不能替代真正的 embedding，只作为兜底和对照基线。

面试时可以说清楚：hybrid 检索里 dense 分支优先用真实 embedding，
hash 只是离线降级；我们会在评测里对比两者。
"""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_CJK_RE = re.compile(r"[一-鿿]")


def _tokens(text: str) -> list[str]:
    text = text.lower()
    tokens: list[str] = []
    # 英文/数字单词
    tokens.extend(_WORD_RE.findall(text))
    # 中文字符 n-gram（2/3 字）
    cjk = "".join(_CJK_RE.findall(text))
    for n in (2, 3):
        if len(cjk) >= n:
            tokens.extend(cjk[i : i + n] for i in range(len(cjk) - n + 1))
    return tokens


class HashEmbedder:
    name = "hash"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _index(self, token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        index = value % self.dim
        sign = 1.0 if (value >> 63) & 1 == 0 else -1.0
        return index, sign

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts: dict[str, int] = {}
            for token in _tokens(text):
                counts[token] = counts.get(token, 0) + 1
            for token, count in counts.items():
                index, sign = self._index(token)
                # sublinear tf，降低高频词主导
                matrix[row, index] += sign * (1.0 + math.log(count))
            norm = np.linalg.norm(matrix[row])
            if norm > 0:
                matrix[row] /= norm
        return matrix
