# 领域文档 RAG 问答

对本地 Markdown/PDF 文档做检索增强问答，强调引用原文与简单评测。

## 文档准备

把你的材料放进 `data/docs/`（建议 20–100 个片段体量）：

- 课程讲义导出的 md/pdf
- 某个开源项目的 docs
- 公司制度/产品 FAQ（脱敏）

## 模型选择（按你环境）

| 方案 | 条件 | 说明 |
|------|------|------|
| A. OpenAI API | 有 Key | 最快出效果：`text-embedding-3-small` + `gpt-4o-mini` |
| B. 本地/免费 | 无 Key | `sentence-transformers` 嵌入 + 任意聊天 API / 本地 Ollama |

默认代码走 **方案 A 接口形态**；无 Key 时可先跑通检索，回答用规则拼接 Top chunks。

## 目标指标

| 指标 | 及格线 | 冲刺线 |
|------|--------|--------|
| 自建 30 题 Top-3 命中率 | ≥ 70% | ≥ 85% |
| 端到端答案可用率（人工） | ≥ 60% | ≥ 75% |
| 引用 | 每答带出处 | README 有样例截图 |

## 快速开始

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
# 可选：set OPENAI_API_KEY=...
python src/ingest.py
python src/query.py "你们的退款政策是什么？"
python src/evaluate.py
python src/app.py
```

## Day 13–18 清单

- [ ] Day13：准备文档、切块（chunk_size/overlap）、建 FAISS 索引
- [ ] Day14：检索调试（至少 10 条 query 肉眼看 Top-3）
- [ ] Day15：接 LLM 生成 + 强制引用 chunk id
- [ ] Day16：写 30 题评测集 `data/eval.jsonl`，跑 evaluate
- [ ] Day17：根据 miss 调整切块/TopK/重排（简单 keyword 或 MMR）
- [ ] Day18：Streamlit/Gradio Demo、README、简历 bullet
