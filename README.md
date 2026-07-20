# AI 实习项目合集（大三暑假冲刺）

三个互补项目：**经典 ML → 深度学习 → RAG 工程**，适合写进实习简历。

| 顺序 | 项目 | 目录 | 状态 | 说明 |
|------|------|------|------|------|
| 1 | 客户流失预测 | `01-churn-prediction/` | ✅ 已完成 | AUC **0.842**，含 SHAP / ROC |
| 2 | 垃圾图像分类 | `02-waste-classifier/` | ✅ 已完成 | Val Acc **94.6%**，含 Demo 图 |
| 3 | 文档 RAG 问答 | `03-doc-rag/` | ✅ 已完成 | 30 题 Hit@3 **100%** |

## 简历三条

1. 基于电信用户数据构建流失预测（LightGBM），验证集 AUC 达 **0.842**；用 SHAP 输出可解释特征报告。  
2. 使用 PyTorch + EfficientNet-B0 完成 TrashNet 6 类垃圾图像分类，验证集准确率达 **94.6%**；部署 Gradio 推理界面。  
3. 搭建领域文档 RAG（切块 + FAISS + 引用回答），30 题评测集 Top-3 命中率达 **100%**；提供 Gradio Demo。  

## 环境建议

- Python 3.10+
- 每个项目独立 `venv` + `requirements.txt`
- 项目 2 有 GPU 会更快；项目 3 无 API Key 也能跑通检索与评测
