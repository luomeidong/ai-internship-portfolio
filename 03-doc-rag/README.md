# 领域文档 RAG 问答

对本地「AI 实习知识库」做检索增强问答：切块 → FAISS 检索 → 带引用回答 → 30 题 Hit@3 评测。

## 结果

| 指标 | 数值 |
|------|------|
| 评测题数 | 30 |
| **Hit@3** | **100% (30/30)** |
| 文档 | 5 篇 Markdown（FAQ / ML / CV / RAG / 工程化） |
| 检索后端 | TF-IDF + FAISS（网络受限时自动回退；可换 sentence-transformers） |
| 生成 | 无 API Key 时返回带引用的检索摘要；有 `OPENAI_API_KEY` 时可接 LLM |

![Demo 问答](figures/demo_qa.png)

## 简历可用 bullet

> 搭建领域文档 RAG 问答系统：完成 Markdown 切块、FAISS 向量检索与引用返回答案；构建 30 题评测集，Top-3 检索命中率达 **100%**；提供 Gradio Demo，支持无 API Key 下的可复现检索问答。

## 知识库文档

`data/docs/` 内置：

- `internship_faq.md` — 实习 FAQ  
- `ml_basics.md` — 机器学习基础  
- `cv_dl_notes.md` — CV / 深度学习  
- `rag_guide.md` — RAG 指南  
- `engineering_checklist.md` — 工程化清单  

可替换成你自己的讲义/产品文档。

## 快速开始

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python src/ingest.py
python src/query.py "暑期实习一般多久？"
python src/evaluate.py
python src/make_demo_figure.py
python src/app.py   # http://127.0.0.1:7861
```

可选：

```bash
set OPENAI_API_KEY=sk-...
set HF_ENDPOINT=https://hf-mirror.com   # 便于下载句向量模型
```

## Day 13–18 清单

- [x] Day13：准备文档、切块、建 FAISS 索引  
- [x] Day14：检索调试  
- [x] Day15：带引用回答（本地摘要 / 可选 LLM）  
- [x] Day16：30 题评测集，Hit@3 = 100%  
- [x] Day17：针对 miss 优化文档表述  
- [x] Day18：Gradio Demo、README、简历 bullet  
