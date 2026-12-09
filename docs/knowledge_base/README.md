# 知识库语料

`sample/` 下是两份**自写示例文档**，用于在没有第三方 PDF 的情况下跑通本地 RAG 链路。它们不是真实行业报告，数字和结论仅用于演示。

支持格式：PDF、DOCX、Markdown、TXT。

## 使用自己的语料

把你的 PDF / Markdown 放到本目录（或子目录），然后重建索引：

```bash
uv run python -m app.rag.ingest \
  --source docs/knowledge_base \
  --index data/index \
  --version v2 \
  --embedding hash
```

查询：

```bash
uv run python -m app.rag.pipeline --query "2026 年电商 AI 应用趋势" --top-k 5
```

## 注意

- 不要提交有版权的第三方报告；公开仓库只保留自写或已授权的语料。
- 索引产物在 `data/index/`，已被 `.gitignore` 忽略。
- 换 embedding 后端时，索引需要按对应维度重建。