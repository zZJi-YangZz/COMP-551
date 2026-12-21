# COMP 551 — Applied Machine Learning (Fall 2025, McGill)

四个 mini-project 的完整提交：代码、图表、报告。

> **说明**：数据集未随仓库提交（Fashion-MNIST、WOS 语料等原始数据体积过大，会在 `.gitignore` 中被忽略）。
> 运行 notebook 前请按各文件夹里 README / notebook 的说明把数据放回 `data/`。

## 目录结构

| 文件夹 | 主题 | 主要内容 |
|---|---|---|
| `A1/` | Linear & Logistic Regression（从零实现） | Parkinson's / Breast Cancer 数据集；解析解 + mini-batch SGD；特征权重、学习曲线、batch size 与学习率扫描；`src/` 里是模型实现 |
| `A2/` | 高斯基函数、偏差-方差分解 | 基函数回归、闭式解、模型选择（训练/验证误差）、L1/L2 正则、偏差-方差分解 |
| `A3/` | 神经网络图像分类（Fashion-MNIST） | MLP 层数对比、激活函数、L1/L2 正则、未归一化输入的对比实验 |
| `A4/` | 文本分类与 LSTM / BERT | 词表构建、LSTM（随机嵌入 / GloVe）、注意力可视化、BERT 微调对比 |

每个文件夹里都有：

- `*.ipynb` —— 源代码 notebook（含已运行的输出）
- `figures/` —— 实验图表
- `writeup.pdf` —— 该项目报告
- `requirements.txt` —— 依赖（A1 单独列出，A2–A4 共用一套）

## 快速开始

```bash
git clone https://github.com/zZJi-YangZz/COMP-551.git
cd COMP-551
pip install -r A1/requirements.txt
jupyter lab
```

## 课程信息

- 课程：COMP 551 — Applied Machine Learning
- 学期：2025 Fall, McGill University

本仓库为作者本人作业留档，仅供学习参考。请勿直接抄用，遵守课程学术诚信规定。
