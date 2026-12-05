import numpy as np
import matplotlib.pyplot as plt


def sigmoid(z):
    """Numerically stable sigmoid function."""
    return np.where(z >= 0,
                    1 / (1 + np.exp(-z)),
                    np.exp(z) / (1 + np.exp(z)))


class Layer:
    """Fully connected neural network layer with orthogonal SVD initialization and Adam optimization."""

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
        # Cache inputs for backpropagation
        self.x = x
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
        else:
            self.a = self.z  # Linear activation for output layer
        return self.a

    def backward(self, da, alpha, beta1=0.9, beta2=0.99, epsilon=1e-8):
        m = self.x.shape[0]
        self.t += 1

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
        else:
            dz = da  # Linear activation derivative is 1

        # Compute parameter gradients and backpropagated error signal
        dw = np.dot(self.x.T, dz) / m
        db = np.sum(dz, axis=0, keepdims=True) / m
        da_prev = np.dot(dz, self.w.T)

        # --- Adam Optimizer ---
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

        # 4. Update weights and biases
        self.w -= alpha * m_w_hat / (np.sqrt(v_w_hat) + epsilon)
        self.b -= alpha * m_b_hat / (np.sqrt(v_b_hat) + epsilon)

        return da_prev


# 1. Synthetic dataset generation: y = sin(x) over [1, 720] degrees with Gaussian noise
x_train_degrees = np.random.uniform(1, 720, (200, 1))
x_train = np.deg2rad(x_train_degrees)

y_train = np.sin(x_train)
y_train += np.random.normal(0, 0.05, y_train.shape)

# 2. Network architecture: 1 -> 64 (tanh) -> 64 (softplus) -> 1 (linear)
l1 = Layer(1, 64, activation="tanh")
l2 = Layer(64, 64, activation="softplus")
l3 = Layer(64, 1, activation="linear")

alpha = 0.01

# 3. Training loop
for epoch in range(5000):
    # Forward pass
    a1 = l1.forward(x_train)
    a2 = l2.forward(a1)
    a3 = l3.forward(a2)

    # Mean Squared Error (MSE) loss
    cost = 0.5 * np.mean((a3 - y_train)**2)

    # Backward pass
    da3 = (a3 - y_train)
    da2 = l3.backward(da3, alpha)
    da1 = l2.backward(da2, alpha)
    l1.backward(da1, alpha)

    if epoch % 500 == 0:
        print(f"Epoch {epoch}: Cost = {cost}")

# 4. Evaluation and visualization
points = np.linspace(1, 720, 100).reshape(-1, 1)
points = np.deg2rad(points)
pred = l3.forward(l2.forward(l1.forward(points)))

plt.scatter(x_train, y_train, color='red', label='Actual Data (Sin)')
plt.plot(points, pred, color='blue', linewidth=3, label='NN Prediction')
plt.title("Neural Network Approximating sin(x)")
plt.legend()
plt.show()
