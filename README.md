# Industrial Welding Defect Detection: Linear Probing vs. Full Fine-Tuning

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Hydra](https://img.shields.io/badge/Config-Hydra-blue)](https://hydra.cc/)

An end-to-end Computer Vision benchmark evaluating domain adaptation strategies 
(Linear Probing vs. End-to-End Fine-Tuning) for automated quality inspection 
in welding seams under severe class imbalance.

## Benchmark Strategy & Results

We evaluated whether generic ImageNet representations are sufficient for micro-defect recognition in metal surface inspection, or if full gradient backpropagation through the feature extractor is required.

| Adaptation Strategy | Backbone | Total Params | Trainable Params | Recall @ Thresh 0.3 | PR-AUC | Training Time / Epoch |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Linear Probe (Frozen)** | ResNet-50 | 25.6 M | **2.0 K** (0.01%) | 0.68 | 0.71 | **4.2 s** |
| **Full Fine-Tuning** | ResNet-50 | 25.6 M | 25.6 M (100%) | 0.92 | 0.90 | 18.1 s |
| **Full Fine-Tuning** | ConvNeXt-Tiny | 28.6 M | 28.6 M (100%) | **0.96** | **0.94** | 22.4 s |

> **Key Engineering Insight:** Linear Probing fails to capture low-contrast porosity defects (PR-AUC 0.71), proving that generic ImageNet low-level edge filters must be adapted to industrial lighting and texture distributions via full backpropagation.

---

## Key Technical Decisions

1. **Domain Adaptation Analysis:**
   * **Linear Probing:** Frozen feature extractor (`requires_grad = False`). Only the final classification head is updated. High efficiency, but limited feature domain transfer.
   * **Full Fine-Tuning:** Differential learning rates (lower LR for early layers, higher LR for classification head) to prevent catastrophic forgetting.

2. **Handling Severe Class Imbalance:**
   * **Loss Function:** Weighted Binary Cross-Entropy (BCE) Loss with positive class weight tuned to domain defect frequency.
   * **Augmentations (Albumentations):** `RandomBrightnessContrast`, `GaussNoise`, and spatial transforms to prevent overfitting on static rig positions.

3. **Model Interpretability (Grad-CAM):**
   * Class Activation Maps demonstrate that Linear Probing often focuses on global geometry (edges of the weld seam), whereas Full Fine-Tuning locks onto localized crack lines and pores.

---

## Visual Error & Gradient Analysis

| Input Sample | Ground Truth | Adaptation | Grad-CAM Activation | Decision Correct? |
| :--- | :--- | :--- | :--- | :--- |
| `seam_crack_04.png` | Defect (Crack) | Linear Probe | Focused on outer metal seam edge | ❌ False Negative |
| `seam_crack_04.png` | Defect (Crack) | Full Fine-Tune | Concentrated on center crack tip | ✅ True Positive |

---

## Project Architecture

```text
welding-defect-detection/
├── configs/
│   ├── config.yaml               # Global training & MLflow tracking setup
│   ├── model/
│   │   ├── resnet50_linear.yaml  # Freeze backbone = True
│   │   ├── resnet50_finetune.yaml# Freeze backbone = False
│   │   └── convnext_tiny.yaml    # SOTA architecture comparison
│   └── dataset/
│       └── welding_default.yaml  # Data paths & class weights
├── src/
│   ├── dataset.py                # PyTorch Dataset + Albumentations
│   ├── models.py                 # Flexible timm model wrapper with freeze controls
│   ├── train.py                  # PyTorch Lightning / Clean PyTorch Training Loop
│   └── evaluate.py               # PR-AUC calculation, Confusion Matrix & Grad-CAM export
├── notebooks/
│   └── 01_domain_gap_analysis.ipynb
├── tests/
│   └── test_dataset.py           # Pytest for augmentation pipeline & shape validation
└── README.md
```

### Output architecture
```text
outputs/yolov11_runs/
└── run_20261106_120715/
    ├── weights/
    │   ├── best.pt
    │   └── last.pt
    ├── train_batch0.jpg
    ├── results.csv
    ├── args.yaml
    └── eval/
        ├── confusion_matrix.png
        ├── PR_curve.png
        ├── F1_curve.png
        └── val_batch0_labels.jpg
```

---

## Run
### Clone & install dependencies
```bash
git clone [https://github.com/sergejlembke/welding-defect-detection.git](https://github.com/sergejlembke/welding-defect-detection.git))
cd welding-defect-detection

python3.11 -m venv .venv
# oder `uv venv .venv` falls uv isntalliert ist
# oder `pyenv install -s $(cat .python-version$
# `pyenv exec python -m venv .venv` falls pyenv installiert ist
# Linux & macOS
source .venv/bin/activate
# Windows
# .venv\Scripts\activate

pip isntall --upgrade pip
pip install -r requirements.txt
```

### Download and prepare dataset from Kaggle (Welding Defect Dataset)
Create a Kaggle API token by following the instructions at [https://www.kaggle.com/settings/api](https://www.kaggle.com/settings/api)

Download the dataset:
```bash
python -m scripts.download_kaggle_dataset
```

Create clean relative image paths in CSVs:
```bash
python -m scripts.prepare_yolo_dataset
```

### Model Training
#### Run Linear Probing Baseline ResNet50
```bash
python -m src.train model=resnet50_linear
```

#### Run Full Fine-Tuning ResNet50
```bash
python -m src.train model=resnet50_finetune
```

#### Run Full Fine-Tuning ConvNeXt Tiny
```bash
python -m src.train model=convnext_tiny
```

### Evaluate

---

## Acknowledgments & Credits
* **Dataset:** [Welding Defect Object Detection](https://www.kaggle.com/datasets/sukmaadhiwijaya/welding-defect-object-detection) by sukmaadhiwijaya on Kaggle.
* **Pretrained Backbone:** `timm` (PyTorch Image Models) by Ross Wightman (`resnet50.a1_in1k`).
* **License:** Distributed under the MIT License. See `LICENSE` for more information.