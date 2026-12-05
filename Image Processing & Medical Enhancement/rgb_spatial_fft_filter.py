import numpy as np
import matplotlib.pyplot as plt
import cv2


def sobel(img):
    """Compute approximate gradient magnitude using horizontal and vertical Sobel kernels."""
    xkernal = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])
    ykernal = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ])

    img_x = cv2.filter2D(img, -1, xkernal)
    img_y = cv2.filter2D(img, -1, ykernal)
    img_filtered = np.abs(img_x) + np.abs(img_y)
    return img_filtered


def sharp(img):
    """Enhance local contrast and edges using a 3x3 Laplacian sharpening kernel."""
    kernal = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])
    img_filtered = cv2.filter2D(img, -1, kernal)
    return img_filtered


def blur(img):
    """Smooth a single-channel image with a 5x5 Gaussian kernel (sigma=1.5)."""
    row, col = 5, 5
    sigma = 1.5
    x = np.linspace(-col / 2, col / 2, col)
    y = np.linspace(-row / 2, row / 2, row)
    X, Y = np.meshgrid(x, y)
    dst = X**2 + Y**2
    gaus_kernal = np.exp(-dst / (2 * sigma**2))
    img_filtered = cv2.filter2D(img, -1, gaus_kernal)
    return img_filtered


def apply_circular_high_pass(channel_img, radius=60):
    """Apply a centered circular frequency-domain mask to a single channel and reconstruct via IFFT."""
    rows, cols = channel_img.shape
    crow, ccol = rows // 2, cols // 2

    # 1. Compute 2D FFT and shift the zero-frequency component to the center
    f_transform = np.fft.fft2(channel_img)
    f_shift = np.fft.fftshift(f_transform)

    # 2. Build circular frequency mask (retains frequencies within the specified radius)
    mask = np.zeros((rows, cols), dtype=np.uint8)
    y, x = np.ogrid[:rows, :cols]
    mask_area = (x - ccol)**2 + (y - crow)**2 <= radius**2
    mask[mask_area] = 1

    # 3. Apply frequency mask
    f_shift_filtered = f_shift * mask

    # 4. Inverse shift and Inverse 2D FFT
    f_ishift = np.fft.ifftshift(f_shift_filtered)
    img_back_complex = np.fft.ifft2(f_ishift)

    # Take magnitude and clip to valid 8-bit unsigned integer range [0, 255]
    img_back = np.abs(img_back_complex)
    img_back = np.clip(img_back, 0, 255).astype(np.uint8)

    return img_back


# 1. Load BGR image and split into individual color channels
color_img = cv2.imread("assets/inputs/histology_tissue.png")
blue_channel, green_channel, red_channel = cv2.split(color_img)

# 2. Apply Sobel edge detection and Laplacian sharpening per channel
sr = sobel(red_channel)
sg = sobel(green_channel)
sb = sobel(blue_channel)

sr = sharp(sr)
sg = sharp(sg)
sb = sharp(sb)

# 3. Apply circular frequency-domain filtering per channel and merge
r = 200
filtered_b = apply_circular_high_pass(sb, radius=r)
filtered_g = apply_circular_high_pass(sg, radius=r)
filtered_r = apply_circular_high_pass(sr, radius=r)

filtered_color_img = cv2.merge((filtered_b, filtered_g, filtered_r))

# 4. Blend filtered detail layer with the original image using float32 arithmetic to avoid overflow
img1_f = filtered_color_img.astype(np.float32)
img2_f = color_img.astype(np.float32)

combined = img1_f + img2_f
normal_result = np.clip(combined, 0, 255).astype(np.uint8)

# Convert from BGR to RGB for Matplotlib visualization
color_img_rgb = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB)
filtered_color_img_rgb = cv2.cvtColor(normal_result, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(12, 6))

plt.subplot(121)
plt.imshow(color_img_rgb)
plt.title('Original Color Image')
plt.axis('off')

plt.subplot(122)
plt.imshow(filtered_color_img_rgb)
plt.title('Color Frequency-Filtered Result')
plt.axis('off')

plt.show()

# --- Optional: 6-Panel Single-Channel FFT Diagnostic Plot ---
# plt.figure(figsize=(15, 10))
#
# plt.subplot(2, 3, 1)
# plt.imshow(img, cmap='gray')
# plt.title('Original Image')
# plt.axis('off')
#
# plt.subplot(2, 3, 2)
# plt.imshow(magnitude_original, cmap='gray')
# plt.title('Original Magnitude Spectrum')
# plt.axis('off')
#
# plt.subplot(2, 3, 3)
# plt.imshow(magnitude_cropped, cmap='gray')
# plt.title('Masked Magnitude Spectrum')
# plt.axis('off')
#
# plt.subplot(2, 3, 4)
# plt.imshow(img_filtered, cmap='gray')
# plt.title('Sobel Edge Map')
# plt.axis('off')
#
# plt.subplot(2, 3, 5)
# plt.imshow(img_filtered_sharp, cmap='gray')
# plt.title('Sharpened Edge Map')
# plt.axis('off')
#
# plt.subplot(2, 3, 6)
# plt.imshow(img_back, cmap='gray')
# plt.title('Reconstructed Image (IFFT)')
# plt.axis('off')
#
# plt.tight_layout()
# plt.show()
