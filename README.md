# Chest X-Ray Classification with CNNs

Binary classification of chest X-rays — **Normal** vs **Pleural Effusion** — comparing two convolutional neural networks (a shallow baseline vs a deeper architecture).

## Dataset

700 grayscale images (350 normal + 350 effusion) from **NIH ChestX-ray14**, resized to 64×64 and min-max normalized to [0, 1].

The images are **not** included in this repository. To run the notebook, place them in the following structure:

```
data/
├── effusion/   # .png images of pleural effusion (label 1)
└── normal/     # .png images of normal chest X-rays (label 0)
```

The notebook reads from `data/` by default (`data_dir = "data"` in the loading cell). Adjust if needed.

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
