# Chest X-Ray Classification with CNNs

Binary classification of chest X-rays — **Normal** vs **Pleural Effusion** — comparing two convolutional neural networks (a shallow baseline vs a deeper architecture), implemented twice to compare frameworks:

| Notebook | Stack |
|---|---|
| `chest_xray_cnn_classification.ipynb` | TensorFlow / Keras + scikit-learn |
| `chest_xray_cnn_classification_pytorch.ipynb` | PyTorch + scikit-learn |

Both notebooks share the same data pipeline, split, architectures, optimizer (Adam, lr 1e-3, batch 32), epochs, seed and evaluation code.

## Dataset

No images are shipped with this repository — **you bring your own**. The notebook is not tied to a specific dataset: drop any `.png` images into two class folders and it will load, preprocess and train on them.

```
data/
├── effusion/   # .png images for class 1
└── normal/     # .png images for class 0
```

Each image is converted to grayscale, resized to 64×64 and min-max normalized to [0, 1], so any resolution or color input works. The notebook reads from `data/` by default (`data_dir = "data"` in the loading cell); rename the folders or change that variable to suit your own classes. `data/` is git-ignored.

The original work used 700 images (350 normal + 350 effusion) from **NIH ChestX-ray14**.

## Models

| | Model 1 | Model 2 |
|---|---|---|
| Conv layers | 2 | 5 |
| Filters | 32 → 64 | 32 → 64 → 128 → 256 → 512 |
| Dense layer | 128 | 512 + 256 |
| Dropout | 0.5 | 0.5 + 0.5 |
| Epochs | 35 | 70 |

## Pipeline

Loading & preprocessing → 80/20 stratified split → train both CNNs → evaluation: ROC/AUC, training curves, confusion matrices, false positive / false negative analysis, and a comparative metrics table (accuracy, precision, recall, F1, AUC).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt  # CPU-only PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cpu
jupyter notebook
```

Open either notebook; figures are written to `results/`. Results are reproducible via a fixed seed (`SEED = 42`), though Keras and PyTorch use different RNGs, so initial weights, shuffling and dropout masks differ between them.

## Keras vs PyTorch results

Test set (140 images), 0.5 threshold, single run with `SEED = 42`.

| Model | Framework | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|---|
| Model 1 (2 Conv) | Keras | 0.7929 | 0.7356 | 0.9143 | 0.8153 | 0.9318 |
| Model 1 (2 Conv) | PyTorch | 0.7786 | 0.7349 | 0.8714 | 0.7974 | 0.8927 |
| Model 2 (5 Conv) | Keras | 0.8429 | 0.8158 | 0.8857 | 0.8493 | 0.9331 |
| Model 2 (5 Conv) | PyTorch | 0.8429 | 0.8000 | 0.9143 | 0.8533 | 0.9202 |

With only 140 test images and validation loss that fluctuates between epochs, differences of a few points between frameworks are within run-to-run noise, not a real framework effect.

## Results folder

Both notebooks save every figure to `results/` (created automatically), suffixed with the framework:

```
results/
├── class_distribution_{keras,pytorch}.png
├── examples_{keras,pytorch}.png
├── roc_individual_{keras,pytorch}.png
├── roc_comparison_{keras,pytorch}.png
├── training_model1_{keras,pytorch}.png
├── training_model2_{keras,pytorch}.png
└── confusion_matrices_{keras,pytorch}.png
```

Comparative ROC curves:

| Keras | PyTorch |
|---|---|
| ![ROC Keras](results/roc_comparison_keras.png) | ![ROC PyTorch](results/roc_comparison_pytorch.png) |

Confusion matrices:

| Keras | PyTorch |
|---|---|
| ![CM Keras](results/confusion_matrices_keras.png) | ![CM PyTorch](results/confusion_matrices_pytorch.png) |
