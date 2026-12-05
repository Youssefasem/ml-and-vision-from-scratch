import cv2
import numpy as np
import matplotlib.pyplot as plt


def pixel_unshuffle(image_path, factor=4):
    """Decompose an RGB image into factor^2 strided sub-images (space-to-depth operation)."""
    # 1. Load image and convert from BGR to RGB
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, c = img_rgb.shape

    # Crop height and width to exact multiples of the downsampling factor
    img_clipped = img_rgb[:h - h % factor, :w - w % factor]

    sub_images = []

    # 2. Extract strided sub-grids across each spatial phase offset (i, j)
    for i in range(factor):
        for j in range(factor):
            sub_img = img_clipped[i::factor, j::factor, :]
            sub_images.append(sub_img)

    return sub_images


# Execute pixel unshuffle and display the N x N grid of sub-images
N = 5
result_images = pixel_unshuffle("assets/inputs/histology_tissue.png", factor=N)

plt.figure(figsize=(25, 25))
for idx, s_img in enumerate(result_images):
    plt.subplot(N, N, idx + 1)
    plt.imshow(s_img)
    plt.title(f"Sub-img {idx}")
    plt.axis('off')

plt.tight_layout()
plt.show()
