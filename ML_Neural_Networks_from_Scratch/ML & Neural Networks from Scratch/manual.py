import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Data loading and preprocessing
df = pd.read_csv('heart.csv')
X = df.drop('target', axis=1).values
y = df['target'].values

# Standardize features to ensure numerical stability of the Hessian matrix
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Prepend a column of ones to incorporate the bias term directly into the weight vector
X = np.c_[np.ones(X.shape[0]), X]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 2. Activation function
def sigmoid(z):
    """Clipped sigmoid activation function to prevent floating-point overflow."""
    z = np.clip(z, -250, 250)
    return 1 / (1 + np.exp(-z))


# 3. Second-order optimization: Newton-Raphson method
def newton_method(X, y, num_iter=10, tol=1e-8):
    """Optimize logistic regression weights using Newton's method (IRLS)."""
    # Initialize weight vector to zeros
    w = np.zeros(X.shape[1])

    for i in range(num_iter):
        # Forward pass: compute predicted probabilities
        preds = sigmoid(np.dot(X, w))

        # First-order derivative (Gradient): (1 / m) * X^T (preds - y)
        gradient = np.dot(X.T, (preds - y)) / len(y)

        # Second-order derivative (Hessian): (1 / m) * X^T W X
        # W is a diagonal matrix of Bernoulli variances: preds * (1 - preds)
        W = np.diag(preds * (1 - preds))
        hessian = np.dot(X.T, np.dot(W, X)) / len(y)
        print(hessian)

        # Newton update step: w_new = w_old - H^(-1) * gradient
        # Solve the linear system H * delta = gradient instead of explicit matrix inversion
        delta = np.linalg.solve(hessian, gradient)
        w -= delta

        # Compute binary cross-entropy loss to monitor convergence
        epsilon = 1e-15
        preds_clipped = np.clip(preds, epsilon, 1 - epsilon)
        loss = -np.mean(y * np.log(preds_clipped) + (1 - y) * np.log(1 - preds_clipped))

        print(f"Iteration {i+1}: Loss = {loss:.4f}")

        # Stop early when the parameter update norm falls below tolerance
        if np.linalg.norm(delta) < tol:
            print(f"Converged at iteration {i+1}!")
            break

    return w


# 4. Training and evaluation
print("Starting Newton's Method Optimization...")
optimal_w = newton_method(X_train, y_train)

test_preds = sigmoid(np.dot(X_test, optimal_w))
test_preds_class = (test_preds >= 0.5).astype(int)
acc = accuracy_score(y_test, test_preds_class)
print(f"\nFinal Test Accuracy: {acc*100:.2f}%")
