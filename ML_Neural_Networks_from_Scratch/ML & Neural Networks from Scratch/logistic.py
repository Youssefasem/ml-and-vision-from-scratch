import numpy as np


def change(w, b, alpha, x_data, y_true):
    """Perform a single gradient descent step for univariate logistic regression."""
    n = len(x_data)

    # 1. Linear combination
    z = x_data * w + b

    # 2. Sigmoid activation mapping linear outputs to probabilities in (0, 1)
    y_pred = 1 / (1 + np.exp(-z))

    # 3. Binary cross-entropy loss (clipped to avoid log(0))
    y_pred_clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)
    cost = -np.mean(y_true * np.log(y_pred_clipped) + (1 - y_true) * np.log(1 - y_pred_clipped))

    # 4. Gradient computation and parameter updates
    error = y_pred - y_true
    dw = np.mean(error * x_data)
    db = np.mean(error)

    w = w - alpha * dw
    b = b - alpha * db

    return w, b, cost


# Sample binary classification dataset
x_train = np.array([1, 2, 3, 4, 5, 6, 4, 7, 5])
y_train = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0])

w, b = 0, 0
alpha = 0.1

# Training loop
for i in range(100):
    w, b, current_cost = change(w, b, alpha, x_train, y_train)
    if i % 10 == 0:
        print(f"Iteration {i}: Cost = {current_cost:.4f}, w = {w:.2f}, b = {b:.2f}")

print(f"\nFinal Parameters: w = {w:.4f}, b = {b:.4f}")
