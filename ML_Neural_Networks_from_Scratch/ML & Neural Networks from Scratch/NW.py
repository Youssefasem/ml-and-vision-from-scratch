import numpy as np
import matplotlib.pyplot as plt


def sigmoid(z):
    """Numerically stable sigmoid function."""
    return np.where(z >= 0,
                    1 / (1 + np.exp(-z)),
                    np.exp(z) / (1 + np.exp(z)))


class Layer:
    """Fully connected neural network layer supporting multiple activations and SGD updates."""

    def __init__(self, input_size, output_size, activation="relu"):
        # Initialize weights using variance scaling and biases to zero
        self.w = np.random.randn(input_size, output_size) * np.sqrt(1. / input_size)
        self.b = np.zeros((1, output_size))
        self.activation = activation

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
            self.a = self.z  # Linear activation for regression output layer
        return self.a

    def backward(self, da, alpha):
        m = self.x.shape[0]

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

        # Compute parameter gradients
        dw = np.dot(self.x.T, dz) / m
        db = np.sum(dz, axis=0, keepdims=True) / m

        # Compute gradient to propagate to the previous layer
        da_prev = np.dot(dz, self.w.T)

        # Update weights and biases via gradient descent
        self.w -= alpha * dw
        self.b -= alpha * db

        return da_prev


# 1. Synthetic dataset generation: 200 samples with 2 normalized features (x1, x2)
x_train = np.random.uniform(0, 1, (200, 2))

# Target surface: y = 3 * x1^2 + 2 * x2 + 5 with additive Gaussian noise
x1 = x_train[:, 0].reshape(-1, 1)
x2 = x_train[:, 1].reshape(-1, 1)

y_train = 3 * (x1**2) + 2 * x2 + 5
y_train += np.random.normal(0, 0.05, y_train.shape)

# 2. Network architecture: 2 -> 64 (softplus) -> 32 (tanh) -> 1 (linear)
l1 = Layer(2, 64, activation="softplus")
l2 = Layer(64, 32, activation="tanh")
l3 = Layer(32, 1, activation="linear")

alpha = 0.001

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

    if epoch % 200 == 0:
        print(f"Epoch {epoch}: Cost = {cost}")

# 4. 3D surface visualization of learned predictions
from mpl_toolkits.mplot3d import Axes3D

# Create a 2D meshgrid over the input domain [0, 1] x [0, 1]
x1_range = np.linspace(0, 1, 30)
x2_range = np.linspace(0, 1, 30)
X1, X2 = np.meshgrid(x1_range, x2_range)

# Flatten meshgrid into a two-column feature matrix for inference
grid_points = np.c_[X1.ravel(), X2.ravel()]

# Run forward pass over the evaluation grid
a1 = l1.forward(grid_points)
a2 = l2.forward(a1)
Z_pred = l3.forward(a2)

# Reshape predictions back to the 30x30 grid shape
Z_pred = Z_pred.reshape(X1.shape)

# Plot predicted 3D surface
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(X1, X2, Z_pred, cmap='viridis', alpha=0.8, edgecolor='none')

ax.set_xlabel('Input X1')
ax.set_ylabel('Input X2')
ax.set_zlabel('NN Prediction Y')
ax.set_title('3D Visualization of Neural Network Surface')
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)

plt.show()
