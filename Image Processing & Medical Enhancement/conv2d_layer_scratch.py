import numpy as np
import cv2
import matplotlib.pyplot as plt


def manual_convolution_2d(image, kernel, stride=1, padding=0):
    """Compute a 2D discrete cross-correlation over a single-channel image using pure NumPy."""
    # 1. Apply zero-padding around the image borders if specified
    if padding > 0:
        image = np.pad(image, ((padding, padding), (padding, padding)), mode='constant', constant_values=0)

    # 2. Extract spatial dimensions of input image and kernel
    img_h, img_w = image.shape
    ker_h, ker_w = kernel.shape

    # 3. Compute output dimensions: floor((N + 2P - F) / S) + 1
    out_h = int((img_h - ker_h) / stride) + 1
    out_w = int((img_w - ker_w) / stride) + 1

    # 4. Allocate output feature map
    feature_map = np.zeros((out_h, out_w))

    # 5. Slide the kernel across the image and compute element-wise dot products
    for i in range(out_h):
        for j in range(out_w):
            curr_h_start = i * stride
            curr_h_end = curr_h_start + ker_h
            curr_w_start = j * stride
            curr_w_end = curr_w_start + ker_w

            region = image[curr_h_start:curr_h_end, curr_w_start:curr_w_end]
            feature_map[i, j] = np.sum(region * kernel)

    return feature_map


class Conv2DLayer:
    """2D convolutional layer with orthogonal SVD weight initialization and einsum forward pass."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, activation="relu"):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = kernel_size
        self.stride = stride
        self.padding = padding
        self.activation = activation

        # Orthogonal weight initialization via Singular Value Decomposition (SVD)
        input_size = in_channels * kernel_size * kernel_size
        output_size = out_channels
        random_matrix = np.random.randn(input_size, output_size)
        u, _, v = np.linalg.svd(random_matrix, full_matrices=False)
        w_flat = u if u.shape == (input_size, output_size) else v.T
        self.w = w_flat.T.reshape(out_channels, in_channels, kernel_size, kernel_size)

        # Apply activation-specific gain scaling
        gain = np.sqrt(2) if activation in ["relu", "leaky_relu"] else 1.0
        self.w = self.w * gain
        self.b = np.zeros((out_channels, 1))

        # Initialize Adam optimizer moment buffers
        self.m_w, self.v_w = np.zeros_like(self.w), np.zeros_like(self.w)
        self.m_b, self.v_b = np.zeros_like(self.b), np.zeros_like(self.b)
        self.t = 0

    def forward(self, x):
        """Run forward pass on a 4D input tensor of shape (batch_size, in_channels, height, width)."""
        self.x = x
        batch_size, in_c, in_h, in_w = x.shape

        if self.padding > 0:
            self.x_padded = np.pad(
                x,
                ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                mode='constant'
            )
        else:
            self.x_padded = x

        p_h, p_w = self.x_padded.shape[2], self.x_padded.shape[3]
        out_h = (p_h - self.k) // self.stride + 1
        out_w = (p_w - self.k) // self.stride + 1

        self.z = np.zeros((batch_size, self.out_channels, out_h, out_w))

        # Convolve input slices with filters using Einstein summation
        for i in range(out_h):
            for j in range(out_w):
                h_start, w_start = i * self.stride, j * self.stride
                h_end, w_end = h_start + self.k, w_start + self.k
                x_slice = self.x_padded[:, :, h_start:h_end, w_start:w_end]
                self.z[:, :, i, j] = np.einsum('bchw,fchw->bf', x_slice, self.w) + self.b.T

        if self.activation == "relu":
            self.a = np.maximum(0, self.z)
        else:
            self.a = self.z
        return self.a


# Load grayscale X-ray image and reshape to 4D tensor: (Batch=1, Channels=1, Height, Width)
img = cv2.imread('assets/inputs/forearm_xray.png', 0)
input_tensor = img.reshape(1, 1, img.shape[0], img.shape[1])

conv_layer = Conv2DLayer(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
output_maps = conv_layer.forward(input_tensor)

# Visualize all 16 resulting feature maps in a 4x4 grid
features = output_maps[0]
fig, axes = plt.subplots(4, 4, figsize=(15, 15))

for i in range(16):
    ax = axes[i // 4, i % 4]
    ax.imshow(features[i, :, :], cmap='gray')
    ax.set_title(f'Filter {i}')
    ax.axis('off')

plt.tight_layout()
plt.show()
