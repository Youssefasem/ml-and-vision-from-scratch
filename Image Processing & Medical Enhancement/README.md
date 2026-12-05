# Image Processing & Medical Enhancement

A collection of spatial-domain, frequency-domain (2D FFT), and convolutional image processing scripts built from scratch with **NumPy**, **OpenCV**, **SciPy**, and **Pillow**. Designed for enhancing low-resolution medical histology slides, X-rays, and dense study diagrams while illustrating the underlying linear algebra and signal processing mechanics.

---

## Visual Results

### 1. Histology Tissue Enhancement & Filtering

| Original Histology (`histology_tissue.p[← Back to Main README](../README.md)

# Image Processing & Medical Enhancement

Spatial-domain, frequency-domain (2D FFT), and convolutional image processing scripts built from scratch with **NumPy**, **OpenCV**, **SciPy**, and **Pillow**. This module focuses on enhancing low-resolution medical histology slides, X-rays, and dense study diagrams while illustrating the underlying linear algebra and signal processing mechanics.

---

## Visual Results

### 1. Histology Tissue Enhancement & Filtering

| Original Histology (`histology_tissue.png`) | Enhanced Output (`histology_enhanced.png`) | Laplacian Edge Filter (`histology_laplacian.png`) |
| :---: | :---: | :---: |
| ![Original Histology](assets/inputs/histology_tissue.png) | ![Enhanced Histology](assets/outputs/histology_enhanced.png) | ![Laplacian Filtered](assets/outputs/histology_laplacian.png) |

### 2. Gaussian Low-Pass Smoothing & Kernel Visualization

![Gaussian Blur Comparison](assets/outputs/histology_gaussian_blur_comparison.png)

### 3. CIELAB Bilateral Denoising + Luminance Sharpening (Diagram Enhancement)

| Original Diagram (`cultivation_mindmap.jpg`) | LAB Bilateral Sharpened (`cultivation_lab_sharpened.png`) |
| :---: | :---: |
| ![Original Diagram](assets/inputs/cultivation_mindmap.jpg) | ![Sharpened Diagram](assets/outputs/cultivation_lab_sharpened.png) |

---

## Module Contents

| File | Description | Key Techniques | Input Image |
| :--- | :--- | :--- | :--- |
| `gaussian_blur_comparison.py` | Applies Gaussian smoothing and renders a side-by-side figure with a 5×5 kernel heatmap inset | `scipy.ndimage.gaussian_filter`, kernel normalization, Pillow compositing | `assets/inputs/histology_tissue.png` |
| `fft_lowpass_filter.py` | Basic 2D Fast Fourier Transform low-pass filtering with spectrum visualization | `np.fft.fft2`, `fftshift`, centered square low-pass mask, IFFT | `assets/inputs/forearm_xray.png` |
| `grayscale_spatial_fft_pipeline.py` | End-to-end grayscale pipeline combining spatial filters with circular FFT masking | Gaussian blur, Sobel edges, Laplacian sharpening, circular FFT mask, 6-panel plot | `assets/inputs/tumor_histopathology.jpg` |
| `rgb_spatial_fft_filter.py` | Per-channel RGB spatial + frequency-domain filtering blended back onto the original image | BGR channel splitting, Sobel, Laplacian, circular FFT mask, float32 blending | `assets/inputs/histology_tissue.png` |
| `lab_bilateral_sharpen.py` | Edge-preserving denoising and luminance-only sharpening in CIELAB space | `cv2.bilateralFilter`, BGR-to-LAB, 3×3 Laplacian on `L` channel, weighted blending | `assets/inputs/cultivation_mindmap.jpg` |
| `ycrcb_butterworth_clahe_sharpen.py` | Frequency-domain High-Frequency Emphasis (HFE) with adaptive local contrast enhancement | YCrCb luminance isolation, 2D Butterworth HFE filter via FFT, `cv2.createCLAHE` | `assets/inputs/cultivation_mindmap.jpg` |
| `pixel_unshuffle.py` | Manual space-to-depth strided sub-sampling into an $N \times N$ grid of sub-images | NumPy strided slicing (`img[i::factor, j::factor, :]`) | `assets/inputs/histology_tissue.png` |
| `conv2d_layer_scratch.py` | Manual 2D convolution and a 4D `Conv2DLayer` class producing 16 feature maps | Orthogonal SVD initialization, `np.einsum` 4D convolution, ReLU, Adam state buffers | `assets/inputs/forearm_xray.png` |
| `im2col_conv_pooling.py` | Educational CNN building blocks using `im2col` patch unfolding | `get_patches` (`im2col`), `max_pooling`, `ConvLayer` (He init + backprop), `OutputLayer` | `assets/inputs/tumor_histopathology.jpg` |

---

## Requirements

* Python 3.8+
* `numpy`
* `opencv-python`
* `matplotlib`
* `scipy`
* `pillow`

```bash
pip install numpy opencv-python matplotlib scipy pillow
```

---

## Usage

Run any script from inside this directory:

```bash
# Spatial and frequency-domain filtering
python gaussian_blur_comparison.py
python fft_lowpass_filter.py
python grayscale_spatial_fft_pipeline.py
python rgb_spatial_fft_filter.py

# Medical & diagram sharpening pipelines
python lab_bilateral_sharpen.py
python ycrcb_butterworth_clahe_sharpen.py

# CNN & computer vision primitives from scratch
python pixel_unshuffle.py
python conv2d_layer_scratch.py
python im2col_conv_pooling.py
```ng`) | Enhanced Output (`histology_enhanced.png`) | Laplacian Edge Filter (`histology_laplacian.png`) |
| :---: | :---: | :---: |
| ![Original Histology](assets/inputs/histology_tissue.png) | ![Enhanced Histology](assets/outputs/histology_enhanced.png) | ![Laplacian Filtered](assets/outputs/histology_laplacian.png) |

### 2. Gaussian Low-Pass Smoothing & Kernel Visualization

![Gaussian Blur Comparison](assets/outputs/histology_gaussian_blur_comparison.png)

### 3. CIELAB Bilateral Denoising + Luminance Sharpening (Diagram Enhancement)

| Original Diagram (`cultivation_mindmap.jpg`) | LAB Bilateral Sharpened (`cultivation_lab_sharpened.png`) |
| :---: | :---: |
| ![Original Diagram](assets/inputs/cultivation_mindmap.jpg) | ![Sharpened Diagram](assets/outputs/cultivation_lab_sharpened.png) |

---

## Module Contents

| File | Description | Key Techniques | Input Image |
| :--- | :--- | :--- | :--- |
| `gaussian_blur_comparison.py` | Applies Gaussian smoothing and renders a side-by-side figure with a 5×5 kernel heatmap inset | `scipy.ndimage.gaussian_filter`, kernel normalization, Pillow compositing | `assets/inputs/histology_tissue.png` |
| `fft_lowpass_filter.py` | Basic 2D Fast Fourier Transform low-pass filtering with spectrum visualization | `np.fft.fft2`, `fftshift`, centered square low-pass mask, IFFT | `assets/inputs/forearm_xray.png` |
| `grayscale_spatial_fft_pipeline.py` | End-to-end grayscale pipeline combining spatial filters with circular FFT masking | Gaussian blur, Sobel edges, Laplacian sharpening, circular FFT mask, 6-panel plot | `assets/inputs/tumor_histopathology.jpg` |
| `rgb_spatial_fft_filter.py` | Per-channel RGB spatial + frequency-domain filtering blended back onto the original image | BGR channel splitting, Sobel, Laplacian, circular FFT mask, float32 blending | `assets/inputs/histology_tissue.png` |
| `lab_bilateral_sharpen.py` | Edge-preserving denoising and luminance-only sharpening in CIELAB space | `cv2.bilateralFilter`, BGR-to-LAB, 3×3 Laplacian on `L` channel, weighted blending | `assets/inputs/cultivation_mindmap.jpg` |
| `ycrcb_butterworth_clahe_sharpen.py` | Frequency-domain High-Frequency Emphasis (HFE) with adaptive local contrast enhancement | YCrCb luminance isolation, 2D Butterworth HFE filter via FFT, `cv2.createCLAHE` | `assets/inputs/cultivation_mindmap.jpg` |
| `pixel_unshuffle.py` | Manual space-to-depth strided sub-sampling into an $N 	imes N$ grid of sub-images | NumPy strided slicing (`img[i::factor, j::factor, :]`) | `assets/inputs/histology_tissue.png` |
| `conv2d_layer_scratch.py` | Manual 2D convolution and a 4D `Conv2DLayer` class producing 16 feature maps | Orthogonal SVD initialization, `np.einsum` 4D convolution, ReLU, Adam state buffers | `assets/inputs/forearm_xray.png` |
| `im2col_conv_pooling.py` | Educational CNN building blocks using `im2col` patch unfolding | `get_patches` (`im2col`), `max_pooling`, `ConvLayer` (He init + backprop), `OutputLayer` | `assets/inputs/tumor_histopathology.jpg` |

---

## Requirements

* Python 3.8+
* `numpy`
* `opencv-python`
* `matplotlib`
* `scipy`
* `pillow`

Install all dependencies with:

```bash
pip install numpy opencv-python matplotlib scipy pillow
```

---

## Usage

Run any script from the repository root directory:

```bash
# Spatial and frequency-domain filtering
python gaussian_blur_comparison.py
python fft_lowpass_filter.py
python grayscale_spatial_fft_pipeline.py
python rgb_spatial_fft_filter.py

# Medical & diagram sharpening pipelines
python lab_bilateral_sharpen.py
python ycrcb_butterworth_clahe_sharpen.py

# CNN & computer vision primitives from scratch
python pixel_unshuffle.py
python conv2d_layer_scratch.py
python im2col_conv_pooling.py
```
