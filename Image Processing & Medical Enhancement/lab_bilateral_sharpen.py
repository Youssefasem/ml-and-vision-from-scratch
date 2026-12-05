import cv2
import numpy as np

# 1. Load source image
img = cv2.imread('assets/inputs/cultivation_mindmap.jpg')
if img is not None:
    # Strip alpha channel if image is 4-channel BGRA
    if len(img.shape) == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # 2. Apply edge-preserving bilateral filtering to suppress noise while keeping text/edges sharp
    # Parameters: diameter=9, sigmaColor=75, sigmaSpace=75
    smooth = cv2.bilateralFilter(img, 9, 75, 75)

    # 3. Convert to CIELAB color space to sharpen luminance (L) independently of chrominance (a, b)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # 4. Apply 3x3 Laplacian sharpening kernel to the luminance channel
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])
    l_sharp = cv2.filter2D(l, -1, kernel)

    # 5. Alpha-blend sharpened luminance with the denoised luminance to prevent haloing/aliasing
    # l_final = weight * l_sharp + (1 - weight) * l
    weight = 0.4
    l_final = cv2.addWeighted(l_sharp, weight, l, 1 - weight, 0)

    # 6. Merge channels, convert back to BGR, and save enhanced output
    final_lab = cv2.merge((l_final, a, b))
    result = cv2.cvtColor(final_lab, cv2.COLOR_LAB2BGR)

    output_path = 'assets/outputs/cultivation_lab_sharpened.png'
    cv2.imwrite(output_path, result)
    print(f"Enhanced image saved successfully to '{output_path}'.")
