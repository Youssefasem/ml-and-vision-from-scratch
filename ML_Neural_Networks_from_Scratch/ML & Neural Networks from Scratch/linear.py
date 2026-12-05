import numpy as np


def change(w, b, alpha, a1, a2):
    """Perform a single gradient descent update step for simple linear regression."""
    # Compute prediction residuals: (w * x + b) - y
    error = (a1 * w + b) - a2

    # Update weight and bias using Mean Squared Error gradients
    w = w - alpha * np.mean(error * a1)
    b = b - alpha * np.mean(error)

    return w, b


# Synthetic 1D training data
a1 = np.array([1, 2, 3, 4, 5, 6])
a2 = np.array([2, 5, 6, 8, 12, 14])

# Initialize parameters and learning rate
w = 0
b = 0
alpha = 0.1

# Run gradient descent for 20 iterations
for i in range(20):
    w, b = change(w, b, alpha, a1, a2)

print(w, b)
