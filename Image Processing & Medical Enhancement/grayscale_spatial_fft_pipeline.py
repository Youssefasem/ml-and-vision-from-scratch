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


def blur(img, sigma=2, row=5, col=5):
    """Smooth an image with a normalized 2D Gaussian kernel."""
    x = np.linspace(-col / 2, col / 2, col)
    y = np.linspace(-row / 2, row / 2, row)
    X, Y = np.meshgrid(x, y)
    dst = X**2 + Y**2
    gaus_kernal = np.exp(-dst / (2 * sigma**2))
    gaus_kernal /= np.sum(gaus_kernal)
    img_filtered = cv2.filter2D(img, -1, gaus_kernal)
    return img_filtered


# 1. Load grayscale histopathology image and apply spatial-domain filters
img = cv2.imread("assets/inputs/tumor_histopathology.jpg", 0)
img_filtered_blur = blur(img)
img_filtered = sobel(img_filtered_blur)
img_filtered_sharp = sharp(img_filtered)

# 2. Transform sharpened edge map into the 2D frequency domain
f_transform = np.fft.fft2(img_filtered_sharp)
f_shift = np.fft.fftshift(f_transform)

# 3. Construct a circular low-pass frequency mask centered at the DC component
rows, cols = f_shift.shape
crow, ccol = rows // 2, cols // 2
mask = np.zeros((rows, cols), dtype=np.uint8)
radius = 150

y, x = np.ogrid[:rows, :cols]
mask_area = (x - ccol)**2 + (y - crow)**2 <= radius**2
mask[mask_area] = 1

# 4. Multiply shifted spectrum by the circular mask and compute log magnitudes
f_shift_cropped = f_shift * mask
magnitude_original = np.log(np.abs(f_shift) + 1)
magnitude_cropped = np.log(np.abs(f_shift_cropped) + 1)

# 5. Reconstruct filtered image via Inverse 2D FFT and normalize to [0, 255]
f_ishift = np.fft.ifftshift(f_shift_cropped)
img_back = np.fft.ifft2(f_ishift)
img_back = np.abs(img_back)
img_back_norm = cv2.normalize(img_back, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)

# 6. Visualize all intermediate spatial and frequency-domain stages
plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(img_filtered_blur, cmap='pink')
plt.title('Gaussian Blurred')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(magnitude_cropped, cmap='hot')
plt.title('Masked Magnitude Spectrum')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(img_filtered, cmap='gray')
plt.title('Sobel Edge Map')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(img_filtered_sharp, cmap='gray')
plt.title('Sharpened Edge Map')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(img_back_norm, cmap='gray')
plt.title('Reconstructed Image (IFFT)')
plt.axis('off')

plt.tight_layout()
plt.show()
