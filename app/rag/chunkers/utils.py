"""切片工具：按句子贪心打包，尽量不切断语义。"""

from __future__ import annotations

import re

# 中英文句子边界；保留分隔符
_SENTENCE_RE = re.compile(r"(?<=[。！？；.!?;])\s*")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_RE.split(text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _hard_split(text: str, max_chars: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    step = max(1, max_chars - overlap)
    for start in range(0, len(text), step):
        piece = text[start : start + max_chars].strip()
        if piece:
            chunks.append(piece)
        if start + max_chars >= len(text):
            break
    return chunks


def pack_sentences(
    text: str,
    *,
    max_chars: int = 700,
    overlap_chars: int = 80,
) -> list[str]:
    """把句子贪心装进不超过 max_chars 的块，块之间按字符重叠。"""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    sentences = split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append("".join(current).strip())
        current = []
        current_len = 0

    for sentence in sentences:
        if len(sentence) > max_chars:
            flush()
            chunks.extend(_hard_split(sentence, max_chars, overlap_chars))
            continue

        if current_len + len(sentence) > max_chars and current:
            flush()
            # 从上一块尾部取 overlap_chars 作为本块开头
            if chunks and overlap_chars > 0:
                tail = chunks[-1][-overlap_chars:]
                # 尽量从句子边界开始，避免半个词
                current = [tail]
                current_len = len(tail)

        current.append(sentence)
        current_len += len(sentence)

    flush()
    return [c for c in chunks if c]


def fixed_windows(text: str, *, max_chars: int = 800, overlap_chars: int = 100) -> list[str]:
    """最朴素的定长窗口，作为 v1 基线。"""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    return _hard_split(text, max_chars, overlap_chars)
