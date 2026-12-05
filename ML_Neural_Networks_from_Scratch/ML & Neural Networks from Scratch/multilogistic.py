import numpy as np


class MedicalLogisticModel:
    """Vectorized multivariate logistic regression classifier trained with gradient descent."""

    def __init__(self, learning_rate=0.01, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def _sigmoid(self, z):
        """Numerically stable sigmoid activation function."""
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X, y):
        """Fit model weights and bias to feature matrix X (m samples, n features) and labels y."""
        m, n = X.shape
        # Initialize weights to zero for all features
        self.weights = np.zeros(n)
        self.bias = 0

        for i in range(self.epochs):
            # 1. Forward pass: linear projection followed by sigmoid
            z = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(z)

            # 2. Vectorized gradient computation
            error = y_pred - y
            dw = (1 / m) * np.dot(X.T, error)
            db = (1 / m) * np.sum(error)

            # 3. Parameter updates
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict_prob(self, X):
        """Return predicted class-1 probabilities for input samples X."""
        z = np.dot(X, self.weights) + self.bias
        return self._sigmoid(z)

    def predict(self, X):
        """Return binary class predictions using a 0.5 probability threshold."""
        return [1 if i > 0.5 else 0 for i in self.predict_prob(X)]
