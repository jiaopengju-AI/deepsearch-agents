"""
智谱/OpenAI 兼容 embedding。

使用 `.env` 里的 `OPENAI_API_KEY` / `OPENAI_BASE_URL`，模型默认 `embedding-3`。
带批量、超时、指数退避；失败时抛异常，由 AutoEmbedder 决定是否降级。
"""

from __future__ import annotations

import os
import time

import numpy as np

from app.config import get_settings


class ZhipuEmbedder:
    name = "zhipu"

    def __init__(self, model: str | None = None, timeout: int = 60, batch_size: int = 16):
        from openai import OpenAI

        settings = get_settings()
        self.model = model or settings.embedding_model
        self.timeout = timeout
        self.batch_size = batch_size
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            timeout=timeout,
        )
        self.dim = 0  # 首次调用后确定

    def _embed_batch(self, batch: list[str]) -> np.ndarray:
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = self.client.embeddings.create(model=self.model, input=batch)
                vectors = [item.embedding for item in response.data]
                matrix = np.asarray(vectors, dtype=np.float32)
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                return matrix / norms
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"embedding 调用失败：{last_error}")

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 1), dtype=np.float32)
        batches = [
            self._embed_batch(texts[i : i + self.batch_size])
            for i in range(0, len(texts), self.batch_size)
        ]
        matrix = np.vstack(batches)
        self.dim = int(matrix.shape[1])
        return matrix
