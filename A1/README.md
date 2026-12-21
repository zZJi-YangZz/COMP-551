# COMP 551 — MiniProject 1  
Linear & Logistic Regression (from scratch) + Analyses

## 1) Project Overview
We implement from-scratch:
- **Linear Regression (analytical closed form + mini-batch SGD)** on the **Parkinson’s Telemonitoring** dataset (target: `motor_UPDRS`).
- **Logistic Regression (full-batch GD + mini-batch GD)** on the **Breast Cancer Wisconsin Diagnostic** dataset.

We follow the assignment Tasks 1–3: data loading/cleaning, model implementations (without scikit-learn estimators), and required experiments (80/20 split baseline; feature weights; learning curves vs training size; batch size sweeps; learning-rate sweeps; and linear analytical vs mini-batch comparison).

---

## 2) Repo Structure
```
.
├── linear_regression_analysis.ipynb       # Parkinson’s Task 3 figures & metrics
├── logistic_regression_analysis.ipynb     # Breast Cancer Task 3 figures, metrics & feature ranking
├── weights_parkinsons_linear.csv          # Saved feature weights (linear regression)
├── weights_breast_logistic.csv            # Saved feature weights / odds ratios (logistic regression)
└── data/
    ├── parkinsons_updrs.data              # UCI Parkinson’s Telemonitoring dataset (place here)
    └── wdbc.data                          # UCI Breast Cancer Wisconsin Diagnostic dataset (place here)
```

---

## 3) Environment / Requirements

```
numpy
pandas
matplotlib
scikit-learn
```

Python ≥ 3.9 recommended.

---

## 4) How to Run
1. Place datasets in `data/` as shown above.
2. Open notebooks in Jupyter/Colab and run **top-to-bottom**.

Figures are auto-saved to `figures/` and weights to `weights_*.csv`.

---

## 5) Deliverables Checklist
- ✅ All notebooks (`.ipynb`)
- ✅ `README.md` (this file)
- ✅ `weights_*.csv` (feature weights)
- ✅ `figures/` (all experiment plots)
