#!/usr/bin/env python
# coding: utf-8

# In[26]:


# Task 1: Acquire, preprocess, and analyze the data
import pandas as pd
import numpy as np
from typing import Tuple, List
#%matplotlib notebook
get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib.pyplot as plt
from IPython.core.debugger import set_trace
import warnings
warnings.filterwarnings('ignore')


# In[27]:


# ---------------------------
# Breast Cancer Wisconsin Dataset
# ---------------------------
def load_breast_cancer_data(path: str = "../data/wdbc.data") -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Load and preprocess Breast Cancer Wisconsin Diagnostic dataset."""
    df = pd.read_csv(path, header=None)

    # Assign column names
    column_names = ['ID', 'Diagnosis'] + [f'feature_{i}' for i in range(1, df.shape[1]-1)]
    df.columns = column_names

    # Drop IDs and map labels
    X = df.drop(columns=['ID', 'Diagnosis']).to_numpy(dtype=float)
    y = df['Diagnosis'].map({'B': 0, 'M': 1}).to_numpy().reshape(-1)

    # Report
    print(f"[Breast Cancer] Missing values: {np.isnan(X).sum()}")
    print(f"[Breast Cancer] Samples: {X.shape[0]}, Features: {X.shape[1]}")
    return X, y, list(df.drop(columns=['ID', 'Diagnosis']).columns)


# In[ ]:


logistic = lambda z: 1./ (1 + np.exp(-z))

def cost_fn(x, y, w):
    N = x.shape[0]
    z = np.dot(x, w)
    y = y.reshape(-1)
    loss = np.mean(np.log(1 + np.exp(-y*z)) if np.all(np.isin(y, [0,1])) else np.nan)
    return loss


# In[29]:


class LogisticRegression:
    
    def __init__(self, add_bias=True, learning_rate=0.1, epsilon=1e-6, max_iters=10000, verbose=False):
        self.add_bias = add_bias
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.max_iters = int(max_iters)
        self.verbose = verbose
        self.w = None
    
    def _add_bias(self, x):
        if self.add_bias:
            N = x.shape[0]
            x = np.column_stack([x, np.ones(N)])
        return x

    def gradient(self, x, y):
        """Compute gradient for logistic regression"""
        N, D = x.shape
        yh = logistic(np.dot(x, self.w))
        grad = np.dot(x.T, yh - y.reshape(-1)) / N
        return grad
    
    def fit(self, x, y):
        if x.ndim == 1:
            x = x[:, None]
        x = self._add_bias(x)
        N, D = x.shape
        self.w = np.zeros(D)
        
        grad_norm = np.inf
        iter_count = 0
        while grad_norm > self.epsilon and iter_count < self.max_iters:
            grad = self.gradient(x, y)
            self.w -= self.learning_rate * grad
            grad_norm = np.linalg.norm(grad)
            iter_count += 1
        
        if self.verbose:
            print(f"Terminated after {iter_count} iterations; gradient norm: {grad_norm:.6f}")
            print(f"Weights: {self.w}")
        return self
    
    def fit_minibatch(self, x, y, batch_size):
        """Fit using mini-batch gradient descent"""
        if x.ndim == 1:
            x = x[:, None]
        x = self._add_bias(x)
        N, D = x.shape
        self.w = np.zeros(D)
        
        grad_norm = np.inf
        iter_count = 0
        while grad_norm > self.epsilon and iter_count < self.max_iters:
            # shuffle indices
            indices = np.random.permutation(N)
            for start in range(0, N, batch_size):
                end = start + batch_size
                batch_idx = indices[start:end]
                grad = self.gradient(x[batch_idx], y[batch_idx])
                self.w -= self.learning_rate * grad
            grad_norm = np.linalg.norm(self.gradient(x, y))
            iter_count += 1
        
        if self.verbose:
            print(f"Mini-batch terminated after {iter_count} iterations; gradient norm: {grad_norm:.6f}")
        return self

    
    def predict_proba(self, x):
        if x.ndim == 1:
            x = x[:, None]
        x = self._add_bias(x)
        return logistic(np.dot(x, self.w))
    
    def predict(self, x, threshold=0.5):
        return (self.predict_proba(x) >= threshold).astype(int)


# In[30]:


from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def main():
    data_path = Path("../data/wdbc.data")
    if not data_path.exists():
        raise FileNotFoundError(
            "Data file '../data/wdbc.data' not found. Please place the WDBC dataset at this path."
        )

    print("==> Loading data...")
    X, y, feature_names = load_breast_cancer_data(str(data_path))

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

    # Full-batch logistic regression
    logreg = LogisticRegression(learning_rate=0.1, max_iters=5000, verbose=True)
    logreg.fit(X_train, y_train)
    y_train_pred = logreg.predict(X_train)
    y_test_pred = logreg.predict(X_test)
    print(f"[Full-batch] Training accuracy: {np.mean(y_train_pred == y_train):.4f}, "
          f"Test accuracy: {np.mean(y_test_pred == y_test):.4f}")
    
    batch_size = 64
    logreg_mb = LogisticRegression(learning_rate=0.1, max_iters=5000, verbose=True)
    logreg_mb.fit_minibatch(X_train, y_train, batch_size)

    # Predictions
    y_train_pred_mb = logreg_mb.predict(X_train)
    y_test_pred_mb = logreg_mb.predict(X_test)

    # Accuracy
    train_acc_mb = np.mean(y_train_pred_mb == y_train)
    test_acc_mb = np.mean(y_test_pred_mb == y_test)
    print(f"[Mini-batch] Training accuracy: {train_acc_mb:.4f}, Test accuracy: {test_acc_mb:.4f}")


if __name__ == "__main__":
    main()

