"""BM25 分词：jieba + 简单停用词。"""

from __future__ import annotations

import re

import jieba

# 只保留中文/英文/数字，去掉标点
_KEEP_RE = re.compile(r"[一-鿿A-Za-z0-9_]+")
_STOPWORDS = {
    "的", "了", "和", "与", "及", "或", "是", "在", "有", "为", "对", "从",
    "中", "上", "下", "个", "这", "那", "我们", "可以", "一个", "以及",
    "今天", "明天", "昨天", "什么", "怎么", "怎么样", "如何", "帮我", "一份",
    "一下", "请", "这个", "那个", "你们", "他们", "现在", "上次", "这次",
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "are",
}


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = []
    for token in jieba.cut(text):
        token = token.strip()
        if not token or token in _STOPWORDS:
            continue
        if _KEEP_RE.fullmatch(token):
            tokens.append(token)
    return tokens
