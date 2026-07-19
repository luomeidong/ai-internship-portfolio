# 客户流失预测（Churn Prediction）

用电信用户表格数据预测是否流失，覆盖特征工程、类别不平衡、模型调参与 SHAP 可解释性。

## 结果（验证集）

| 模型 | ROC-AUC | F1（阈值优化后） |
|------|---------|------------------|
| Logistic Regression（基线） | 0.834 | 0.623 |
| **LightGBM（调参后）** | **0.842** | **0.637** |

- 相对基线 AUC 提升约 **+0.008**
- 3 折 CV 最优 AUC ≈ **0.849**
- 最佳模型参数见 `figures/metrics_summary.json`

![ROC 对比](figures/roc_curve.png)

![SHAP 特征解释](figures/shap_summary.png)

**SHAP 要点（可写进面试口述）**：月付合同、低 tenure、无 Online Security / Tech Support、光纤套餐、电子支票支付，与更高流失风险相关。

## 简历可用 bullet

> 基于 Telco 电信用户数据构建流失预测模型：完成特征工程与类别不平衡处理，使用 LightGBM + RandomizedSearchCV 调参，验证集 ROC-AUC 达 **0.842**（较逻辑回归基线提升约 **0.8pp**）；用 SHAP 识别月付合同、tenure、增值服务缺失等关键流失驱动因素。

## 数据集

- [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- 下载后放到：`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

## 快速开始

```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
pip install -r requirements.txt
python src/train.py      # 训练 + 调参 + 导出 ROC
python src/explain.py    # 导出 SHAP 图
# 若已有模型、只想重画 ROC：
python src/plot_roc.py
```

## 项目结构

```
01-churn-prediction/
├── data/raw/              # 原始 csv（本地放置，默认不入库）
├── figures/               # README 用图（roc / shap / 指标摘要）
├── outputs/               # 本地产物：模型 joblib、完整 metrics
├── src/
│   ├── preprocess.py      # 清洗与特征工程
│   ├── train.py           # 基线 + LightGBM 调参
│   ├── explain.py         # SHAP
│   └── plot_roc.py        # ROC 对比图
├── requirements.txt
└── README.md
```

## 完成清单

- [x] 数据清洗、划分 train/val
- [x] 特征工程（tenure 分桶、费用交叉、服务计数、合同/支付标志等）
- [x] Logistic 基线 + LightGBM（scale_pos_weight）
- [x] RandomizedSearchCV 调参，导出 `metrics.json`
- [x] SHAP 解释图 + ROC 对比图
- [x] README / 简历 bullet 定稿
