import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("assets/inputs/tumor_histopathology.jpg")


def get_patches(image, filter_size, stride):
    """Extract flattened sliding-window patches (im2col) from a (C, H, W) image tensor."""
    c, h, w = image.shape
    patches = []
    print(h)
    for i in range(0, h - filter_size + 1, stride):
        for j in range(0, w - filter_size + 1, stride):
            patch = image[:, i:i + filter_size, j:j + filter_size]
            patches.append(patch.flatten())
    return np.array(patches)


def filtered(image, filter_kernel):
    """Apply a 3x3 multi-channel filter via im2col matrix multiplication."""
    # Transpose image from (H, W, C) to (C, H, W)
    image_ready = image.transpose(2, 0, 1)

    c, h, w = image_ready.shape
    f_size = 3
    stride = 1

    # Compute output spatial dimensions
    out_h = (h - f_size) // stride + 1
    out_w = (w - f_size) // stride + 1

    # Extract patches (im2col) and compute dot product with reshaped kernel
    patches = get_patches(image_ready, f_size, stride)
    w_col = filter_kernel.reshape(1, 10)
    out = np.dot(patches, w_col.T)

    return out.reshape(10, out_h, out_w)


def max_pooling(feature_map, size=2, stride=2):
    """Perform 2D max pooling over a (C, H, W) feature map."""
    c, h, w = feature_map.shape

    out_h = (h - size) // stride + 1
    out_w = (w - size) // stride + 1

    pooled_out = np.zeros((c, out_h, out_w))

    for ch in range(c):
        for i in range(0, h - size + 1, stride):
            for j in range(0, w - size + 1, stride):
                window = feature_map[ch, i:i + size, j:j + size]
                print(window)
                pooled_out[ch, i // stride, j // stride] = np.max(window)

    return pooled_out


class ConvLayer:
    """Convolutional layer using He initialization, im2col forward pass, and SGD backward updates."""

    def __init__(self, num_filters, input_channels, filter_size, stride=1, padding=0):
        self.num_filters = num_filters
        self.input_channels = input_channels
        self.filter_size = filter_size
        self.stride = stride
        self.padding = padding

        # He initialization scaled for ReLU activations
        limit = np.sqrt(2 / (input_channels * filter_size**2))
        self.w = np.random.randn(num_filters, input_channels, filter_size, filter_size) * limit
        self.b = np.zeros((num_filters, 1))

    def forward(self, x):
        """Compute forward pass on a (C, H, W) input using im2col matrix multiplication."""
        self.x = x
        c, h, w = x.shape

        self.out_h = (h + 2 * self.padding - self.filter_size) // self.stride + 1
        self.out_w = (w + 2 * self.padding - self.filter_size) // self.stride + 1

        # 1. Unfold input patches into 2D matrix (im2col)
        self.x_col = get_patches(x, self.filter_size, self.stride)

        # 2. Flatten filter kernels into rows
        w_col = self.w.reshape(self.num_filters, -1)

        # 3. Compute matrix product: (num_patches, num_filters)
        out = np.dot(self.x_col, w_col.T) + self.b.T

        # 4. Reshape output back to (num_filters, out_h, out_w)
        return out.T.reshape(self.num_filters, self.out_h, self.out_w)

    def backward(self, dout, learning_rate):
        """Compute parameter gradients (dW, db) and apply gradient descent updates."""
        # 1. Reshape incoming gradient from (num_filters, out_h, out_w) to 2D
        dout_flat = dout.reshape(self.num_filters, -1)

        # 2. Compute weight gradient
        dw_col = np.dot(dout_flat.T, self.x_col)
        self.dw = dw_col.reshape(self.w.shape)

        # 3. Compute bias gradient
        self.db = np.sum(dout, axis=(1, 2)).reshape(self.num_filters, 1)

        # 4. Update weights and biases (note: computing dX requires a col2im inverse mapping)
        self.w -= learning_rate * self.dw
        self.b -= learning_rate * self.db

        return None


class OutputLayer:
    """Binary classification output layer with sigmoid activation and cross-entropy gradient."""

    def __init__(self, input_size):
        self.w = np.random.randn(input_size, 1) * 0.01
        self.b = np.zeros((1, 1))

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def forward(self, x):
        """Compute forward pass on a flattened feature vector."""
        self.x = x
        self.z = np.dot(x, self.w) + self.b
        self.a = self.sigmoid(self.z)
        return self.a

    def backward(self, y_true, learning_rate):
        """Compute gradients for binary cross-entropy loss and propagate dX backward."""
        dz = self.a - y_true

        dw = np.dot(self.x.T, dz)
        db = np.sum(dz)

        self.w -= learning_rate * dw
        self.b -= learning_rate * db

        return np.dot(dz, self.w.T)


# Instantiate a sample convolutional layer
l = ConvLayer(1, 3, 3)

# --- Optional: Example 3-Channel Kernel Stack & Filtering Test ---
# blue_channel, green_channel, red_channel = cv2.split(img)
#
# filter_stack = np.array([
#     [[ 0, -1,  0],
#      [-1,  5, -1],
#      [ 0, -1,  0]],
#     [[-1,  0,  1],
#      [-2,  0,  2],
#      [-1,  0,  1]],
#     [[-1, -2, -1],
#      [ 0,  0,  0],
#      [ 1,  2,  1]]
# ])
#
# result = filtered(img, filter_stack)
# plt.imshow(result, cmap='gray')
# plt.show()

# --- Optional: Quick 4x4 Max-Pooling Verification ---
# test_map = np.array([[[1, 5, 2, 3],
#                       [4, 8, 1, 0],
#                       [9, 2, 4, 1],
#                       [0, 6, 7, 2]]])
#
# pooled = max_pooling(test_map)
# print("Feature map before pooling (4x4):\n", test_map[0])
# print("\nFeature map after pooling (2x2):\n", pooled[0])
