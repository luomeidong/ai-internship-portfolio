# 垃圾图像分类（Transfer Learning）

用 PyTorch 迁移学习做多分类，并提供 Gradio 推理 Demo。

## 数据集

任选其一（推荐 A，体积小、好出结果）：

- **A. TrashNet**（纸/玻璃/金属/塑料等）：搜 `garythung/trashnet`
- **B. Kaggle Garbage Classification**

放到 `data/raw/`，整理成：

```
data/raw/
  train/<class>/*.jpg
  val/<class>/*.jpg
```

可用 `src/prepare_split.py` 从单一文件夹按 8:2 划分。

## 目标指标

| 指标 | 及格线 | 冲刺线 |
|------|--------|--------|
| Val Accuracy | ≥ 85% | ≥ 90% |
| Demo | 本地可推理 | README 含截图 |

## 快速开始

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/prepare_split.py --src data/raw/all --dst data/raw
python src/train.py
python src/app.py
```

## Day 6–12 清单

- [ ] Day6：下数据、划分、确认类别平衡、跑通 DataLoader
- [ ] Day7：ResNet18 / EfficientNet-B0 基线训练 10–15 epoch
- [ ] Day8：增强（翻转、颜色抖动）+ 学习率调度
- [ ] Day9：混淆矩阵 + 错误样本文件夹 `outputs/errors/`
- [ ] Day10：换 backbone 或调参，锁定最佳权重
- [ ] Day11：Gradio Demo + README 截图
- [ ] Day12：补训练曲线、简历 bullet、整理 commit
