#!/usr/bin/env python
# coding: utf-8

# # **COMP 551 MiniProject 1**

# In[65]:


# Task 1: Acquire, preprocess, and analyze the data
import pandas as pd
import numpy as np
from typing import Tuple, List

# %matplotlib notebook
get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib.pyplot as plt
from IPython.core.debugger import set_trace
import warnings
warnings.filterwarnings('ignore')


# ---------------------------
# Parkinson's Telemonitoring Dataset
# ---------------------------
def load_parkinsons_data(path: str = "../data/parkinsons_updrs.data") -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Load and preprocess the Parkinson's Telemonitoring dataset."""
    df = pd.read_csv(path)

    # Drop subject IDs if present
    if 'subject#' in df.columns:
        df = df.drop(columns=['subject#'])

    # Features + target
    X = df.drop(columns=['motor_UPDRS']).to_numpy(dtype=float)
    y = df['motor_UPDRS'].to_numpy().reshape(-1)

    # Report
    print(f"[Parkinson's] Missing values: {np.isnan(X).sum()}")
    print(f"[Parkinson's] Samples: {X.shape[0]}, Features: {X.shape[1]}")
    return X, y, list(df.drop(columns=["motor_UPDRS"]).columns)


# In[66]:


# Task 2.1: Implement analytical linear regression solution for Dataset 1
class LinearRegression:
    def __init__(self, add_bias=True):
        self.add_bias = add_bias
        self.w = None
        pass
    
    def fit(self, x: np.ndarray, y: np.ndarray):
        if x.ndim == 1:
            x = x[:, None]                         # add one dimension for features
        N = x.shape[0]
        if self.add_bias:
            x = np.column_stack([x, np.ones(N)])   # add bias by appending a constant-1 feature
        # alternatively: self.w = np.linalg.inv(x.T @ x) @ x.T @ y
        # Normal Equation: w = (X^T X)^(-1) X^T y
        XtX = x.T @ x          # (d+1, d+1)
        Xty = x.T @ y          # (d+1,)
        self.w = np.linalg.inv(XtX) @ Xty
        return self
    
    def predict(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 1:
            x = x[:, None]
        N = x.shape[0]

        if self.add_bias:
            x = np.column_stack([x, np.ones(N)])
        return x @ self.w  # yhat = X θ


# In[67]:


class LinearRegressionMiniBatch:
    """
    Train linear regression with mini-batch SGD (minimizing MSE).
    Objective:
        J(w) = (1/2m) * ||X_b w - y||^2
    Gradient for each batch:
        grad = X_b^T (X_b w - y) / m
    Note: keeps the same convention as the closed-form version—automatically
    adds a bias column (constant 1) on the left.
    """

    def __init__(self,
                 add_bias: bool = True,        # whether to automatically add a bias column (constant 1)
                 learning_rate: float = 1e-3,  # learning rate η (try 0.001, 0.005, 0.01)
                 batch_size: int = 32,         # mini-batch size (try 32, 64, 128)
                 max_epochs: int = 200,        # maximum number of training epochs (full passes over data)
                 tol: float = 1e-6,            # convergence tolerance based on ||Δw||
                 shuffle: bool = True,         # whether to shuffle samples each epoch
                 verbose: bool = True):        # whether to print training logs
        self.add_bias = add_bias
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.tol = tol
        self.shuffle = shuffle
        self.verbose = verbose
        self.w = None                         # parameter vector (incl. intercept): shape=(d+1,)
        self.loss_history_ = []               # record training MSE at the end of each epoch

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        """Append a column of ones on the left if add_bias=True. Ensure X is 2D."""
        if X.ndim == 1:
            X = X[:, None]                    # (N,) -> (N,1)
        if not self.add_bias:
            return X
        N = X.shape[0]
        return np.column_stack([np.ones(N), X])  # -> [1, x1, x2, ..., xd]
    
    @staticmethod
    def _batch_grad(Xb: np.ndarray, yb: np.ndarray, w: np.ndarray) -> np.ndarray:
        """
        Compute the gradient for one mini-batch:
            grad = X_b^T (X_b w - y_b) / m
        where m is the number of samples in this batch.
        """
        m = Xb.shape[0]
        err = Xb @ w - yb                      # prediction error e = X_b w - y_b
        return (Xb.T @ err) / m                # gradient per formula

    @staticmethod
    def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Squared Error MSE = mean((y - ŷ)^2)."""
        return float(np.mean((y_true - y_pred) ** 2))

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit parameters w using mini-batch SGD."""
        # 1) Prepare data: add bias column; flatten y to shape (N,)
        X = self._add_bias(np.asarray(X))
        y = np.asarray(y).reshape(-1)

        # 2) Initialize parameters
        N, D = X.shape
        self.w = np.zeros(D) if self.w is None else self.w.copy()

        # 3) RNG for shuffling indices; keep a copy of previous parameters
        rng = np.random.default_rng(42)
        last_w = self.w.copy()

        # 4) Train for several epochs (each epoch iterates over the dataset once)
        for epoch in range(1, self.max_epochs + 1):
            # 4.1 Optionally shuffle each epoch to stabilize SGD convergence
            if self.shuffle:
                perm = rng.permutation(N)
                X, y = X[perm], y[perm]

            # 4.2 Iterate mini-batches and apply one gradient update per batch
            for start in range(0, N, self.batch_size):
                end = min(start + self.batch_size, N)
                Xb = X[start:end]              # features for this batch
                yb = y[start:end]              # targets for this batch

                g = self._batch_grad(Xb, yb, self.w)   # gradient for this batch
                self.w -= self.learning_rate * g       # SGD update: w ← w − η·grad

            # 4.3 Record and check convergence: compute full-dataset training MSE and ||Δw||
            y_hat = X @ self.w
            loss = self._mse(y, y_hat)
            self.loss_history_.append(loss)

            # If parameter change is small enough (||Δw|| < tol), we consider it converged
            if np.linalg.norm(self.w - last_w) < self.tol:
                if self.verbose:
                    print(f"[Mini-batch] Converged at epoch {epoch} | "
                          f"Δw={np.linalg.norm(self.w - last_w):.2e} | MSE={loss:.6f}")
                break
            last_w[:] = self.w

            # Optional: print logs every few epochs
            if self.verbose and epoch % 50 == 0:
                print(f"[Mini-batch] epoch {epoch:4d} | MSE={loss:.6f}")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prediction: ŷ = X_b @ w (bias column added just like in fit)."""
        X = self._add_bias(np.asarray(X))
        return X @ self.w

    @property
    def intercept_(self) -> float:
        """Return the intercept (bias) term b (valid when add_bias=True)."""
        if not self.add_bias:
            raise AttributeError("No intercept when add_bias=False")
        return float(self.w[0])

    @property
    def coef_(self) -> np.ndarray:
        """Return the feature weight vector w (excluding intercept)."""
        return self.w[1:] if self.add_bias else self.w


# In[68]:


# Test on Parkinson's dataset
from pathlib import Path
from sklearn.model_selection import train_test_split

def main():
    data_path = Path("../data/parkinsons_updrs.data")
    if not data_path.exists():
        raise FileNotFoundError(
            "Data file '../data/parkinsons_updrs.data' not found. Please place the Parkinson's dataset at this path."
        )

    print("==> Loading data...")
    X_all, y_all, feat_names = load_parkinsons_data(str(data_path))
    print(f"Number of samples: {X_all.shape[0]} | Number of features: {X_all.shape[1]}")
    print(f"First 5 feature names: {feat_names[:5]}")
    print(f"All feature names: {feat_names}")

    Xtr, Xte, ytr, yte = train_test_split(X_all, y_all, test_size=0.2, random_state=42)

    X_mean = Xtr.mean(axis=0)
    X_std  = Xtr.std(axis=0) + 1e-8   # avoid division by zero
    Xtr_s  = (Xtr - X_mean) / X_std
    Xte_s  = (Xte - X_mean) / X_std

    print("\n==> Training closed-form solution (Normal Equation)...")
    model = LinearRegression(add_bias=True).fit(Xtr_s, ytr)   # use standardized Xtr_s
    ytr_hat = model.predict(Xtr_s)
    yte_hat = model.predict(Xte_s)
    print(f"Train MSE: {mse(ytr, ytr_hat):.4f}")
    print(f"Test  MSE: {mse(yte, yte_hat):.4f}")

    # Training mini-batch SGD
    print("\n==> Training mini-batch SGD...")
    model_mb = LinearRegressionMiniBatch(
        add_bias=True,
        learning_rate=1e-3,   # start with 1e-3; if unstable, lower to 1e-4
        batch_size=64,
        max_epochs=300,
        tol=1e-7,
        verbose=True
    ).fit(Xtr_s, ytr)   # use standardized Xtr_s

    ytr_hat_mb = model_mb.predict(Xtr_s)
    yte_hat_mb = model_mb.predict(Xte_s)
    print(f"[Mini-batch]   Train MSE: {mse(ytr, ytr_hat_mb):.4f}")
    print(f"[Mini-batch]   Test  MSE: {mse(yte, yte_hat_mb):.4f}")

    # (Optional) plot learning curve
    plt.figure(figsize=(4.2,3.2))
    plt.plot(model_mb.loss_history_)
    plt.xlabel("Epoch")
    plt.ylabel("MSE (train, on full X each epoch)")
    plt.title("Mini-batch SGD Learning Curve")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
