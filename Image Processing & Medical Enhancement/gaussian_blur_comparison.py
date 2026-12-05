import numpy as np
from PIL import Image, ImageDraw, ImageFont
import scipy.ndimage as ndimage
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# Load the histology tissue image and convert to grayscale
img = Image.open('assets/inputs/histology_tissue.png')
img_gray = img.convert('L')
img_gray_array = np.array(img_gray, dtype=np.uint8)

# Standard deviation (sigma) controlling the strength of Gaussian smoothing
sigma_value = 5.0

# Apply a 2D Gaussian low-pass filter to attenuate high-frequency noise
filtered_img_array_float = ndimage.gaussian_filter(img_gray_array, sigma=sigma_value)
filtered_img_array = np.clip(filtered_img_array_float, 0, 255).astype(np.uint8)

# Construct a 5x5 Gaussian kernel for the figure inset visualization
k_size = 5
kernel = np.zeros((k_size, k_size))
center = k_size // 2
sigma_kernel = 1.0

for i in range(k_size):
    for j in range(k_size):
        dist_sq = (i - center)**2 + (j - center)**2
        kernel[i, j] = np.exp(-dist_sq / (2 * sigma_kernel**2))

# Normalize kernel weights to sum to 1.0
kernel_normalized = kernel / np.sum(kernel)


def create_comparison_figure(original, filtered, kernel_matrix, sigma, filename):
    """Build and save a side-by-side grayscale Gaussian blur comparison with a kernel heatmap inset."""
    h, w = original.shape
    spacer_width = 20
    combined_width = w * 2 + spacer_width
    combined_img_array = np.ones((h + 120, combined_width), dtype=np.uint8) * 255

    # Place original and filtered images onto the white canvas
    combined_img_array[60:h + 60, :w] = original
    combined_img_array[60:h + 60, w + spacer_width:] = filtered

    combined_img = Image.fromarray(combined_img_array)

    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except IOError:
        font = ImageFont.load_default()

    draw = ImageDraw.Draw(combined_img)
    draw.text((w // 2, 18), "Original (Grayscale)", fill=0, font=font, anchor="mt")
    draw.text((w + spacer_width + w // 2, 18), f"Gaussian Blur (sigma={sigma:.1f})", fill=0, font=font, anchor="mt")

    # Render the normalized 5x5 Gaussian kernel as a colormap heatmap inset
    norm = Normalize(vmin=0, vmax=np.max(kernel_matrix))
    kernel_heatmap = plt.cm.viridis(norm(kernel_matrix))[:, :, :3]
    kernel_heatmap_uint8 = (kernel_heatmap * 255).astype(np.uint8)
    kernel_heatmap_img = Image.fromarray(kernel_heatmap_uint8).resize((80, 80), Image.NEAREST)

    # Paste kernel inset into the bottom center margin
    combined_img.paste(kernel_heatmap_img, (combined_width // 2 - 40, h + 15))
    draw.text((combined_width // 2, h + 100), "Gaussian Kernel (5x5)", fill=0, font=font, anchor="mt")

    combined_img.save(filename)


output_path = 'assets/outputs/histology_gaussian_blur_comparison.png'
create_comparison_figure(img_gray_array, filtered_img_array, kernel_normalized, sigma_value, output_path)
print(f"Gaussian blur comparison figure saved to '{output_path}' (sigma={sigma_value}).")
