import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def sigmoid(z):
    """Numerically stable sigmoid function."""
    return np.where(z >= 0,
                    1 / (1 + np.exp(-z)),
                    np.exp(z) / (1 + np.exp(z)))


class Layer:
    """Fully connected layer with orthogonal SVD initialization, L2 regularization, and AdamW updates."""

    def __init__(self, input_size, output_size, activation="relu"):
        # 1. Sample a random Gaussian matrix
        random_matrix = np.random.randn(input_size, output_size)

        # 2. Apply Singular Value Decomposition (SVD) to obtain an orthogonal matrix
        u, _, v = np.linalg.svd(random_matrix, full_matrices=False)

        # 3. Select the orthogonal factor matching the layer dimensions
        if u.shape == (input_size, output_size):
            self.w = u
        else:
            self.w = v

        # 4. Scale by activation-specific gain (sqrt(2) compensates for zeroed negatives in ReLU variants)
        gain = np.sqrt(2) if activation in ["relu", "leaky_relu"] else 1.0
        self.w = self.w * gain

        self.b = np.zeros((1, output_size))
        self.activation = activation

        # Initialize Adam first-moment (m) and second-moment (v) buffers
        self.m_w, self.v_w = np.zeros_like(self.w), np.zeros_like(self.w)
        self.m_b, self.v_b = np.zeros_like(self.b), np.zeros_like(self.b)
        self.t = 0  # Time step counter

    def forward(self, x):
        # Cache standardized input activations for backpropagation
        self.x = (x - np.mean(x, axis=0)) / np.std(x, axis=0)
        self.z = np.dot(x, self.w) + self.b
        if self.activation == "relu":
            self.a = np.maximum(0, self.z)
        elif self.activation == "tanh":
            self.a = np.tanh(self.z)
        elif self.activation == "softplus":
            # Softplus: ln(1 + e^z), computed via log1p for numerical stability
            self.a = np.log1p(np.exp(self.z))
        elif self.activation == "leaky_relu":
            self.a = np.where(self.z > 0, self.z, 0.01 * self.z)
        elif self.activation == "sigmoid":
            self.a = sigmoid(self.z)
        else:
            self.a = self.z  # Linear activation for output layer
        return self.a

    def backward(self, da, alpha, beta1=0.9, beta2=0.99, epsilon=1e-8, is_output_layer=False, lambd=0.1):
        m = self.x.shape[0]
        self.t += 1

        if is_output_layer and self.activation == "sigmoid":
            # For binary cross-entropy with sigmoid output, dz simplifies directly to (A - Y)
            dz = da
        else:
            # Compute pre-activation gradient (dz) based on activation derivative
            if self.activation == "relu":
                dz = da * (self.z > 0)
            elif self.activation == "tanh":
                dz = da * (1 - np.power(self.a, 2))
            elif self.activation == "leaky_relu":
                dz = da * np.where(self.z > 0, 1, 0.01)
            elif self.activation == "softplus":
                # Derivative of Softplus is Sigmoid(z)
                dz = da * sigmoid(self.z)
            elif self.activation == "sigmoid":
                dz = da * (self.a * (1 - self.a))
            else:
                dz = da  # Linear activation derivative is 1

        # Compute parameter gradients with L2 penalty and backpropagated error signal
        dw = np.dot(self.x.T, dz) / m + (lambd / m) * self.w
        db = np.sum(dz, axis=0, keepdims=True) / m
        da_prev = np.dot(dz, self.w.T)

        # --- AdamW Optimizer ---
        # 1. Update biased first-moment estimate (momentum)
        self.m_w = beta1 * self.m_w + (1 - beta1) * dw
        self.m_b = beta1 * self.m_b + (1 - beta1) * db

        # 2. Update biased second-moment estimate (adaptive scaling)
        self.v_w = beta2 * self.v_w + (1 - beta2) * (dw**2)
        self.v_b = beta2 * self.v_b + (1 - beta2) * (db**2)

        # 3. Compute bias-corrected moment estimates
        m_w_hat = self.m_w / (1 - beta1**self.t)
        m_b_hat = self.m_b / (1 - beta1**self.t)
        v_w_hat = self.v_w / (1 - beta2**self.t)
        v_b_hat = self.v_b / (1 - beta2**self.t)

        # 4. Apply decoupled weight decay alongside adaptive moment updates
        weight_decay = (alpha * lambd / m) * self.w

        self.w -= (alpha * m_w_hat / (np.sqrt(v_w_hat) + epsilon)) + weight_decay
        self.b -= (alpha * m_b_hat / (np.sqrt(v_b_hat) + epsilon))

        return da_prev


# 1. Load and preprocess the heart disease dataset
df = pd.read_csv('heart.csv')
df = df.drop_duplicates()

# Separate 13 clinical features from binary target label
X_raw = df.drop('target', axis=1).values
y = df['target'].values.reshape(-1, 1)

# Standardize features to zero mean and unit variance
X = (X_raw - np.mean(X_raw, axis=0)) / np.std(X_raw, axis=0)

# Shuffle dataset indices before partitioning
indices = np.random.permutation(X.shape[0])
X = X[indices]
y = y[indices]

# 2. K-Fold Cross-Validation setup
k = 5
fold_size = len(X) // k
accuracies = []

for i in range(k):
    # Define validation fold boundaries
    start_idx = i * fold_size
    end_idx = (i + 1) * fold_size if i != k - 1 else len(X)

    # Split validation fold
    X_test = X[start_idx:end_idx]
    y_test = y[start_idx:end_idx]

    # Concatenate remaining folds for training
    X_train = np.concatenate([X[:start_idx], X[end_idx:]])
    y_train = np.concatenate([y[:start_idx], y[end_idx:]])

    # Alternative 80/20 holdout split:
    # indices = np.random.permutation(X.shape[0])
    # split_idx = int(0.8 * X.shape[0])
    # train_idx, test_idx = indices[:split_idx], indices[split_idx:]
    # X_train, X_test = X[train_idx], X[test_idx]
    # y_train, y_test = y[train_idx], y[test_idx]

    # Initialize network architecture: 13 -> 24 (tanh) -> 3 (tanh) -> 1 (sigmoid)
    l1 = Layer(13, 24, activation="tanh")
    l2 = Layer(24, 3, activation="tanh")
    l3 = Layer(3, 1, activation="sigmoid")

    alpha = 0.001
    lambd = 0.7
    costs = []
    best_cost = float('inf')
    patience = 500  # Stop training if cost does not improve for 500 consecutive epochs
    wait = 0

    # 3. Training loop
    for epoch in range(1000):
        m = X_train.shape[0]
        # Forward pass
        a1 = l1.forward(X_train)
        a2 = l2.forward(a1)
        a3 = l3.forward(a2)

        # Binary cross-entropy loss with numerical clipping
        a3_clipped = np.clip(a3, 1e-10, 1 - 1e-10)
        cross_entropy_cost = -np.mean(y_train * np.log(a3_clipped) + (1 - y_train) * np.log(1 - a3_clipped))

        # L2 regularization penalty across all layer weights
        L2_regularization_cost = (lambd / (2 * m)) * (
            np.sum(np.square(l1.w)) + np.sum(np.square(l2.w)) + np.sum(np.square(l3.w))
        )

        # Total regularized cost
        cost = cross_entropy_cost + L2_regularization_cost
        if epoch % 10 == 0:
            costs.append(cost)

        # Early stopping check
        if cost < best_cost:
            best_cost = cost
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            print(f"Early stopping triggered at epoch {epoch}: no further cost improvement.")
            break

        # Backward pass
        da3 = (a3 - y_train)
        da2 = l3.backward(da3, alpha, is_output_layer=True, lambd=lambd)
        da1 = l2.backward(da2, alpha, lambd=lambd)
        l1.backward(da1, alpha, lambd=lambd)

    # Evaluate model on the current validation fold
    test_a1 = l1.forward(X_test)
    test_a2 = l2.forward(test_a1)
    test_a3 = l3.forward(test_a2)

    test_predictions = (test_a3 >= 0.5).astype(int)
    accuracy = np.mean(test_predictions == y_test) * 100
    accuracies.append(accuracy)
    print(f"Fold {i+1} Accuracy: {accuracy:.2f}%")

    # Plot learning curve for the current fold
    plt.plot(costs)
    plt.ylabel('Cost')
    plt.xlabel('Epochs (x10)')
    plt.title(f"Learning Curve - Fold {i+1}")
    plt.show()

print(f"\nMean Cross-Validation Accuracy: {np.mean(accuracies):.2f}%")
