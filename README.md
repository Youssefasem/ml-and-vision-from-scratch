# ML & Medical Image Processing from Scratch

A personal collection of first-principles implementations in **NumPy**, **OpenCV**, and **SciPy**, covering core machine learning algorithms, neural network internals, and spatial/frequency-domain image enhancement applied to clinical data and medical imaging.

The goal of this repository is to build a solid mental model of how these algorithms behave under the hood—without relying on high-level deep learning frameworks like PyTorch or TensorFlow.

---

## Repository Overview

| Module | Focus Area | Highlights |
| :--- | :--- | :--- |
| [**ML & Neural Networks from Scratch**](./ML%20%26%20Neural%20Networks%20from%20Scratch/) | Tabular ML, Optimization & MLPs | Linear/Logistic Regression, exact Newton-Raphson (Hessian), manual Backprop, SVD Orthogonal Init, Adam/AdamW, L2 Regularization, 5-Fold CV on `heart.csv`. |
| [**Image Processing & Medical Enhancement**](./Image%20Processing%20%26%20Medical%20Enhancement/) | Spatial/FFT Filtering & CNN Primitives | 2D FFT & Butterworth HFE, CIELAB Bilateral Sharpening, Sobel/Laplacian pipelines, Pixel Unshuffle, manual `Conv2D` (`np.einsum`), and `im2col` + Max Pooling. |

---

## Visual Highlights

| Original Histology | Enhanced Output | Laplacian Edge Filter |
| :---: | :---: | :---: |
| ![Original Histology](./Image%20Processing%20%26%20Medical%20Enhancement/assets/inputs/histology_tissue.png) | ![Enhanced Histology](./Image%20Processing%20%26%20Medical%20Enhancement/assets/outputs/histology_enhanced.png) | ![Laplacian Filtered](./Image%20Processing%20%26%20Medical%20Enhancement/assets/outputs/histology_laplacian.png) |

---

## Getting Started

### Prerequisites

Python 3.8+ with the following packages:

```bash
pip install numpy pandas matplotlib scikit-learn opencv-python scipy pillow
```

### Running the Scripts

Navigate into either module directory before running its scripts so relative paths to `heart.csv` and `assets/` resolve correctly:

```bash
# Example: Run the 5-Fold CV Neural Network with AdamW
cd "ML & Neural Networks from Scratch"
python hearteignadamw.py

# Example: Run the CIELAB Bilateral Sharpening pipeline
cd "../Image Processing & Medical Enhancement"
python lab_bilateral_sharpen.py
```

For detailed script tables and mathematical notes, see the individual module READMEs linked above.
