# ML & Neural Networks from Scratch

A collection of foundational machine learning algorithms and multi-layer neural networks implemented from first principles using **NumPy**. This repository progresses from univariate linear and logistic regression to second-order Newton-Raphson optimization and fully connected neural networks featuring orthogonal SVD initialization, Adam/AdamW optimizers, L2 regularization, early stopping, and K-fold cross-validation.

---
[← Back to Main README](../README.md)

# ML & Neural Networks from Scratch

Foundational machine learning algorithms and multi-layer neural networks implemented from first principles using **NumPy**. This module progresses from univariate linear and logistic regression to second-order Newton-Raphson optimization and fully connected neural networks featuring orthogonal SVD initialization, Adam/AdamW optimizers, L2 regularization, early stopping, and K-fold cross-validation.

---

## Module Contents

| File | Algorithm / Model | Optimization & Key Concepts | Dataset / Task |
| :--- | :--- | :--- | :--- |
| `linear.py` | Univariate Linear Regression | Gradient Descent, MSE loss | Synthetic 1D linear data |
| `logistic.py` | Univariate Logistic Regression | Gradient Descent, Sigmoid, Binary Cross-Entropy | Synthetic 1D binary classification |
| `multilogistic.py` | Multivariate Logistic Regression (`MedicalLogisticModel`) | Vectorized Gradient Descent, numerically stable Sigmoid | Reusable class for tabular binary classification |
| `manual.py` | Multivariate Logistic Regression | **Newton-Raphson Method** (exact Gradient & Hessian via `np.linalg.solve`) | `heart.csv` (Heart Disease classification) |
| `NW.py` | 3-Layer Neural Network (`2 -> 64 -> 32 -> 1`) | Manual Backpropagation, SGD, Softplus & Tanh, 3D surface plotting | Synthetic 2D non-linear surface ($3x_1^2 + 2x_2 + 5$) |
| `NWlog_optimize.py` | 3-Layer Neural Network (`1 -> 64 -> 64 -> 1`) | Manual Backpropagation, **Adam Optimizer** (bias-corrected moments) | Synthetic $\ln(x)$ approximation with Gaussian noise |
| `NWsin_optimize.py` | 3-Layer Neural Network (`1 -> 64 -> 64 -> 1`) | **Orthogonal SVD Weight Initialization** + Adam Optimizer | Synthetic $\sin(x)$ approximation over $[1^\circ, 720^\circ]$ |
| `hearteignadamw.py` | 3-Layer Neural Network (`13 -> 24 -> 3 -> 1`) | Orthogonal SVD Init, **AdamW** (decoupled weight decay), L2 Regularization, Early Stopping, 5-Fold Cross-Validation | `heart.csv` (Heart Disease classification) |
| `heart.csv` | Tabular Clinical Dataset | 1,025 rows (deduplicated in training), 13 clinical features + binary `target` | Used by `manual.py` and `hearteignadamw.py` |

---

## Key Mathematical Components Implemented

* **Activation Functions & Analytical Derivatives:** ReLU, Leaky ReLU, Tanh, Softplus ($\ln(1 + e^z)$ with `np.log1p` stability and Sigmoid derivative), numerically stable Sigmoid, and Linear activations.
* **Weight Initialization:**
  * Variance scaling ($\mathcal{N}(0, 1) \cdot \sqrt{1 / n_{\text{in}}}$).
  * **Orthogonal Initialization via SVD** (`np.linalg.svd`) with activation-specific gain scaling ($\sqrt{2}$ for ReLU/Leaky ReLU).
* **Optimizers Built from Scratch:**
  * First-order **Batch Gradient Descent**.
  * Second-order **Newton-Raphson Method** computing the exact diagonal variance matrix $W = \text{diag}(\hat{y}(1-\hat{y}))$ and Hessian $H = \frac{1}{m}X^T W X$.
  * **Adam** with first- and second-moment tracking and bias correction.
  * **AdamW** incorporating decoupled weight decay alongside L2 regularization.
* **Evaluation & Regularization:**
  * Feature standardization (zero mean, unit variance).
  * L2 weight penalty, patience-based Early Stopping, and manual 5-Fold Cross-Validation with per-fold learning curve visualizations.

---

## Requirements

* Python 3.8+
* `numpy`
* `pandas` (for `manual.py` and `hearteignadamw.py`)
* `matplotlib` (for visualization scripts)
* `scikit-learn` (used in `manual.py` for `StandardScaler`, `train_test_split`, and `accuracy_score`)

```bash
pip install numpy pandas matplotlib scikit-learn
```

---

## Usage

Run any script from inside this directory (ensure `heart.csv` remains in the same folder when running `manual.py` or `hearteignadamw.py`):

```bash
# Basic regression and classification
python linear.py
python logistic.py

# Second-order Newton's method on heart.csv
python manual.py

# Neural networks for function approximation
python NW.py
python NWlog_optimize.py
python NWsin_optimize.py

# Neural network with SVD init, AdamW, and 5-Fold CV on heart.csv
python hearteignadamw.py
```
## Module Contents

| File | Algorithm / Model | Optimization & Key Concepts | Dataset / Task |
| :--- | :--- | :--- | :--- |
| `linear.py` | Univariate Linear Regression | Gradient Descent, MSE loss | Synthetic 1D linear data |
| `logistic.py` | Univariate Logistic Regression | Gradient Descent, Sigmoid, Binary Cross-Entropy | Synthetic 1D binary classification |
| `multilogistic.py` | Multivariate Logistic Regression (`MedicalLogisticModel`) | Vectorized Gradient Descent, numerically stable Sigmoid | Reusable class for tabular binary classification |
| `manual.py` | Multivariate Logistic Regression | **Newton-Raphson Method** (exact Gradient & Hessian via `np.linalg.solve`) | `heart.csv` (Heart Disease classification) |
| `NW.py` | 3-Layer Neural Network (`2 -> 64 -> 32 -> 1`) | Manual Backpropagation, SGD, Softplus & Tanh, 3D surface plotting | Synthetic 2D non-linear surface ($3x_1^2 + 2x_2 + 5$) |
| `NWlog_optimize.py` | 3-Layer Neural Network (`1 -> 64 -> 64 -> 1`) | Manual Backpropagation, **Adam Optimizer** (bias-corrected moments) | Synthetic $\ln(x)$ approximation with Gaussian noise |
| `NWsin_optimize.py` | 3-Layer Neural Network (`1 -> 64 -> 64 -> 1`) | **Orthogonal SVD Weight Initialization** + Adam Optimizer | Synthetic $\sin(x)$ approximation over $[1^\circ, 720^\circ]$ |
| `hearteignadamw.py` | 3-Layer Neural Network (`13 -> 24 -> 3 -> 1`) | Orthogonal SVD Init, **AdamW** (decoupled weight decay), L2 Regularization, Early Stopping, 5-Fold Cross-Validation | `heart.csv` (Heart Disease classification) |
| `heart.csv` | Tabular Clinical Dataset | 1,025 rows (deduplicated in training), 13 clinical features + binary `target` | Used by `manual.py` and `hearteignadamw.py` |

---

## Key Mathematical Components Implemented

* **Activation Functions & Analytical Derivatives:** ReLU, Leaky ReLU, Tanh, Softplus ($\ln(1 + e^z)$ with `np.log1p` stability and Sigmoid derivative), numerically stable Sigmoid, and Linear activations.
* **Weight Initialization:**
  * Variance scaling ($\mathcal{N}(0, 1) \cdot \sqrt{1 / n_{	ext{in}}}$).
  * **Orthogonal Initialization via SVD** (`np.linalg.svd`) with activation-specific gain scaling ($\sqrt{2}$ for ReLU/Leaky ReLU).
* **Optimizers Built from Scratch:**
  * First-order **Batch Gradient Descent**.
  * Second-order **Newton-Raphson Method** computing the exact diagonal variance matrix $W = 	ext{diag}(\hat{y}(1-\hat{y}))$ and Hessian $H = rac{1}{m}X^T W X$.
  * **Adam** with first- and second-moment tracking and bias correction.
  * **AdamW** incorporating decoupled weight decay alongside L2 regularization.
* **Evaluation & Regularization:**
  * Feature standardization (zero mean, unit variance).
  * L2 weight penalty, patience-based Early Stopping, and manual 5-Fold Cross-Validation with per-fold learning curve visualizations.

---

## Requirements

* Python 3.8+
* `numpy`
* `pandas` (for `manual.py` and `hearteignadamw.py`)
* `matplotlib` (for visualization scripts)
* `scikit-learn` (used in `manual.py` for `StandardScaler`, `train_test_split`, and `accuracy_score`)

Install all dependencies with:

```bash
pip install numpy pandas matplotlib scikit-learn
```

---

## Usage

Run any script directly from the repository root directory (ensure `heart.csv` remains in the same directory when running `manual.py` or `hearteignadamw.py`):

```bash
# Basic regression and classification
python linear.py
python logistic.py

# Second-order Newton's method on heart.csv
python manual.py

# Neural networks for function approximation
python NW.py
python NWlog_optimize.py
python NWsin_optimize.py

# Neural network with SVD init, AdamW, and 5-Fold CV on heart.csv
python hearteignadamw.py
```
