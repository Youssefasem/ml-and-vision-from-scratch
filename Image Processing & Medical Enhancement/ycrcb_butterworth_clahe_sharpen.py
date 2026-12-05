import numpy as np
import cv2
import matplotlib.pyplot as plt

img = cv2.imread('assets/inputs/cultivation_mindmap.jpg')
if img is not None:
    # Convert to YCrCb color space to process luminance (Y) without distorting chroma
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    rows, cols = y.shape
    crow, ccol = rows // 2, cols // 2

    # 1. Construct a smooth 2D Butterworth high-pass filter to avoid ringing artifacts
    x, y_grid = np.meshgrid(np.linspace(-1, 1, cols), np.linspace(-1, 1, rows))
    dist = np.sqrt(x**2 + y_grid**2)

    # Cutoff frequency (D0) and filter order (n)
    D0 = 0.5
    n = 2
    butterworth = 1 / (1 + (D0 / (dist + 1e-10))**(2 * n))

    # 2. High-Frequency Emphasis (HFE) filter: preserves background brightness (a) while boosting edges (b)
    a, b = 1.2, 1.0
    hfe_filter = a + b * butterworth

    # 3. Apply HFE filter in the 2D Fourier domain and reconstruct luminance via IFFT
    f_shift = np.fft.fftshift(np.fft.fft2(y))
    f_boosted = f_shift * hfe_filter
    y_processed = np.abs(np.fft.ifft2(np.fft.ifftshift(f_boosted)))

    # 4. Normalize and apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
    y_processed_uint8 = np.uint8(cv2.normalize(y_processed, None, 0, 255, cv2.NORM_MINMAX))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y_final = clahe.apply(y_processed_uint8)

    # 5. Merge channels, convert back to BGR, save, and display
    result = cv2.cvtColor(cv2.merge([y_final, cr, cb]), cv2.COLOR_YCrCb2BGR)
    output_path = 'assets/outputs/cultivation_butterworth_clahe.png'
    cv2.imwrite(output_path, result)

    print(f"Enhanced image saved successfully to '{output_path}'.")
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()
