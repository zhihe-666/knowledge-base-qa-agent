# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

知识库问答 Agent：支持 Markdown 和 DOCX 文档导入，通过混合检索（稠密 + BM25 + RRF + Rerank）回答用户问题，集成图片处理流水线（OmniParser + PaddleOCR + Qwen-VL）。

Design doc: `项目知识库构建方案.md` — source of truth for architecture decisions. Read before making significant changes.

## Running

```bash
source .venv/bin/activate
python main.py   # ingests docs/ then runs a demo query
```

No tests or linting. Python 3.10, virtualenv at `.venv/`.

## Architecture

**Ingest:**
1. 扫描 `docs/` 目录，发现 `.md` + `.docx` 文件
2. DOCX 文件通过 `DocxConverter` 转为 markdown，提取嵌入图片到 `docs/images/`
3. Markdown 文件直接读取内容
4. 图片处理流水线（`ImagePipeline`）：
   - OmniParser（YOLO + Florence-2）→ UI 元素检测
   - PaddleOCR → 文字提取
   - Qwen-VL（ollama）→ 语义描述
   - 纯文字图判定：无 UI 元素 + OCR 文字 > 200 字符
5. `MarkdownChunker` 层次化解析 + token-aware 切分
6. `Embedder`（bge-small-zh-v1.5）→ 向量化
7. `VectorStore`（ChromaDB）→ 持久化到 `./chroma_db`
8. `BM25Index` → 稀疏索引（jieba 分词）
9. `MetadataDB`（SQLite）→ 元数据记录到 `./knowledge_metadata.db`
10. UI 元素记录到 `ui_elements` 表

**Query:**
1. 问题 → embed → 稠密检索（ChromaDB）+ 稀疏检索（BM25）
2. RRF 融合 → Rerank（bge-reranker）精排
3. 返回 top_k 结果，含 heading-path 上下文

**Chroma collections:** `business_kb` + `ui_interaction_kb`（已创建，但 ingestion 只写 business_kb）

**Chunking:** `MarkdownChunker` 跟踪 heading 层级栈。表格和图片独立成 chunk，标记 `chunk_type`。超 `hard_limit`（2048 token）的 chunk 递归字符切分，64-token overlap。Token 计数用 `tiktoken`（cl100k_base）或字符估算（~2.5 chars/token）。Chunk ID = md5(filepath + first 100 chars)，重复导入幂等。

**Embedding model:** `BAAI/bge-small-zh-v1.5`（512 dim，中文优化，~95MB）。换模型会使所有存储的 embedding 失效。

**SQLite metadata:** `MetadataDB` 管理四张表 — `knowledge_metadata`（chunk 来源、审批状态）、`version_check_log`（定期同步报告）、`feedback`（用户评分）、`ui_elements`（UI 元素：type/text/bbox/ocr_text）。

**Image pipeline constraint:** OmniParser 必须在 PaddleOCR 之前跑，避免 Paddle 占 tensor 内存后 OmniParser 报 `Tensor holds no memory`。

**DOCX 转换:** `DocxConverter` 用 `python-docx` 解析，heading 按 level 映射 `#`，表格转 markdown 格式，嵌入图片提取到 `docs/images/`，返回 markdown 字符串 + 图片列表（含 base64）。

**VLM integration:** Qwen-VL 通过 ollama REST API 调用（`qwen3-vl:4b`），timeout 180s（首次加载模型慢）。

## Dependencies

关键版本约束（已验证）：
- `transformers==4.45.0`（Florence-2 需要 SDPA 支持）
- `numpy<2`（chromadb 0.4.24 用已废弃的 `np.float_`）
- `paddleocr` 2.x API（`ocr.ocr()` 不是 `predict()`）
- `python-docx`（DOCX 解析）

## Not yet implemented

版本验证、HTTP search API、三 collection 路由（design doc 计划 `business_kb` + `ui_interaction_kb` + `tech_kb`，当前只写 business_kb）。

## Conventions

Print statements and inline comments use Chinese. Keep that convention.
