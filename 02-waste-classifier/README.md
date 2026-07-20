# 垃圾图像分类（Transfer Learning）

用 PyTorch + EfficientNet-B0 对 TrashNet 做 6 类垃圾分类，并提供 Gradio 推理 Demo。

## 结果（验证集）

| 指标 | 数值 |
|------|------|
| Best Val Accuracy | **94.6%** |
| 设备 | CUDA（RTX 5060 Ti） |
| 类别 | cardboard / glass / metal / paper / plastic / trash |
| 数据划分 | train 2024 / val 503 |

已超过冲刺线（≥90%）。

![训练曲线](figures/training_curve.png)

![混淆矩阵](figures/confusion_matrix.png)

![Demo 预测示例](figures/demo_prediction.png)

## 简历可用 bullet

> 基于 TrashNet 构建 6 类垃圾图像分类模型：使用 PyTorch + EfficientNet-B0 迁移学习，结合数据增强与 Cosine 学习率调度，验证集准确率达 **94.6%**；导出混淆矩阵与错误样本分析，并提供 Gradio 实时推理 Demo。

## 数据集

- [TrashNet](https://github.com/garythung/trashnet)（`dataset-resized.zip`）
- 重新下载：  
  `https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip`

## 环境

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 快速开始

```bash
python src/check_data.py
python src/train.py                 # 已有 outputs/best.pt 可跳过
python src/make_demo_figure.py      # 生成 README 用 Demo 图
python src/app.py                   # http://127.0.0.1:7860
```

## Day 6–12 清单

- [x] Day6：下数据、划分、确认类别、跑通 DataLoader
- [x] Day7：EfficientNet-B0 基线训练
- [x] Day8：增强 + Cosine 学习率调度
- [x] Day9：混淆矩阵 + `outputs/errors/`
- [x] Day10：锁定最佳权重 `outputs/best.pt`
- [x] Day11：Gradio Demo + Demo 预测图
- [x] Day12：简历 bullet、README 定稿、push GitHub
