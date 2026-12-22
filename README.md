# COMP 551 — Applied Machine Learning (Fall 2025, McGill)

Full submissions for the four mini-projects: code, figures, and reports.

> **Notes**: Datasets are not included in this repository (raw data such as Fashion-MNIST and the WOS corpus is too large, so they are ignored in `.gitignore`).
> Before running the notebooks, put the data back under `data/` following the instructions in each folder's README / notebook.

## Repository Structure

| Folder | Topic | Contents |
|---|---|---|
| `A1/` | Linear & Logistic Regression (from scratch) | Parkinson's / Breast Cancer datasets; analytical solution + mini-batch SGD; feature weights, learning curves, batch-size and learning-rate sweeps; model implementations in `src/` |
| `A2/` | Gaussian basis functions, bias–variance decomposition | Basis-function regression, closed-form solution, model selection (training/validation error), L1/L2 regularization, bias–variance decomposition |
| `A3/` | Neural-network image classification (Fashion-MNIST) | MLP depth comparison, activation functions, L1/L2 regularization, experiments with non-normalized inputs |
| `A4/` | Text classification and LSTM / BERT | Vocabulary construction, LSTM (random embeddings / GloVe), attention visualization, BERT fine-tuning comparison |

Each folder contains:

- `*.ipynb` — source notebooks (with executed outputs)
- `figures/` — experiment plots
- `writeup.pdf` — report for that project
- `requirements.txt` — dependencies (listed separately for A1; A2–A4 share one set)

## Quick Start

```bash
git clone https://github.com/zZJi-YangZz/COMP-551.git
cd COMP-551
pip install -r A1/requirements.txt
jupyter lab
```

## Course Information

- Course: COMP 551 — Applied Machine Learning
- Term: Fall 2025, McGill University

This repository is a personal archive of coursework, for study reference only. Please do not copy it directly, and follow your course's academic-integrity policy.
