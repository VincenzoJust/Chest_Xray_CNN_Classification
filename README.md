# Chest X-Ray Classification with CNNs

Binary classification of chest X-rays — **Normal** vs **Pleural Effusion** — comparing two convolutional neural networks (a shallow baseline vs a deeper architecture).

## Dataset

No images are shipped with this repository — **you bring your own**. The notebook is not tied to a specific dataset: drop any `.png` images into two class folders and it will load, preprocess and train on them.

```
data/
├── effusion/   # .png images for class 1
└── normal/     # .png images for class 0
```

Each image is converted to grayscale, resized to 64×64 and min-max normalized to [0, 1], so any resolution or color input works. The notebook reads from `data/` by default (`data_dir = "data"` in the loading cell); rename the folders or change that variable to suit your own classes.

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
pip install -r requirements.txt
jupyter notebook chest_xray_cnn_classification.ipynb
```

Results are reproducible via a fixed seed (`SEED = 42`).
