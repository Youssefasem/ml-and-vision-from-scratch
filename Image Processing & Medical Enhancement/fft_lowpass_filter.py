import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load medical X-ray image in grayscale
img = cv2.imread('assets/inputs/forearm_xray.png', 0)

# Compute 2D Fast Fourier Transform and shift zero-frequency component to center
f = np.fft.fft2(img)
fshift = np.fft.fftshift(f)

# Compute log magnitude spectrum for visualization
magnitude = np.log(np.abs(fshift) + 1)

# Construct a centered square low-pass frequency mask of half-width r
rows, cols = img.shape
crow, ccol = rows // 2, cols // 2

mask = np.zeros((rows, cols), np.uint8)
r = 30
mask[crow - r:crow + r, ccol - r:ccol + r] = 1

# Apply low-pass mask in the frequency domain
fshift_filtered = fshift * mask

# Reconstruct spatial-domain image via Inverse 2D FFT
f_ishift = np.fft.ifftshift(fshift_filtered)
img_back = np.fft.ifft2(f_ishift)
img_back = np.abs(img_back)

# Display original image, frequency spectrum, and low-pass filtered result
plt.figure(figsize=(10, 6))

plt.subplot(131), plt.imshow(img, cmap='gray'), plt.title('Original')
plt.subplot(132), plt.imshow(magnitude, cmap='gray'), plt.title('Magnitude Spectrum')
plt.subplot(133), plt.imshow(img_back, cmap='gray'), plt.title('Low-Pass Filtered')

plt.show()
