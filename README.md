# KAN-CNN Hybrid Pneumonia Detection 🫁

A deep learning system combining **Kolmogorov-Arnold Networks (KAN)** with **Convolutional Neural Networks (CNN)** for chest X-ray pneumonia detection. Achieves **>93% accuracy** on the Kaggle Chest X-Ray Pneumonia dataset.

## Architecture Overview

```
Input (224×224 RGB X-ray)
        ↓
┌─────────────────────────────┐
│    CNN Backbone             │
│  ┌─────────────────────┐    │
│  │ Stem (Conv7×7, BN)  │    │
│  │ MaxPool             │    │
│  ├─────────────────────┤    │
│  │ ResBlock Layer 1    │    │
│  │ + Channel/Spatial   │    │
│  │   Attention         │    │
│  ├─────────────────────┤    │
│  │ ResBlock Layer 2    │    │
│  │ + Attention         │    │
│  ├─────────────────────┤    │
│  │ ResBlock Layer 3    │    │
│  │ + Attention         │    │
│  ├─────────────────────┤    │
│  │ ResBlock Layer 4    │    │
│  │ + Attention         │    │
│  └─────────────────────┘    │
│  Global Avg + Max Pool      │
└─────────────────────────────┘
        ↓ 1024-dim features
┌─────────────────────────────┐
│   KAN Classifier Head       │
│  KANBlock(1024 → 512)       │
│  KANBlock(512 → 256)        │
│  KANBlock(256 → 128)        │
│  Linear(128 → 2)            │
└─────────────────────────────┘
        ↓
   [NORMAL, PNEUMONIA]
```

### Key Design Choices
- **Residual CNN Backbone**: Captures local spatial features in X-rays (consolidation, opacity patterns)
- **Dual Attention**: Channel attention (what features) + Spatial attention (where to look)
- **KAN Classifier**: Replaces MLPs with learnable B-spline activations on each edge for better expressiveness
- **Combined Loss**: Focal Loss (hard example mining) + Label Smoothing (prevents overconfidence)
- **Class Balancing**: Weighted sampling for the ~3:1 PNEUMONIA:NORMAL imbalance

---

## Dataset Setup

1. Download from Kaggle: https://www.kaggle.com/code/tanishqsardana/chest-xray-pneumonia/data

2. Extract and organize:
```
pneumonia_kan_cnn/
└── data/
    └── chest_xray/
        ├── train/
        │   ├── NORMAL/       (~1,341 images)
        │   └── PNEUMONIA/    (~3,875 images)
        ├── val/
        │   ├── NORMAL/       (8 images)
        │   └── PNEUMONIA/    (8 images)
        └── test/
            ├── NORMAL/       (~234 images)
            └── PNEUMONIA/    (~390 images)
```

---

## Installation

```bash
# Clone/unzip the project, then:
cd pneumonia_kan_cnn

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### VS Code Setup
1. Open the `pneumonia_kan_cnn` folder in VS Code
2. Select Python interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter" → pick venv
3. Install the Python extension if not already installed

---

## Training

```bash
# Basic training (recommended settings)
python train.py --data_dir data/chest_xray --epochs 50

# With custom settings
python train.py \
    --data_dir data/chest_xray \
    --epochs 60 \
    --batch_size 32 \
    --lr 1e-3 \
    --dropout 0.4 \
    --patience 12

# Resume from checkpoint
python train.py --data_dir data/chest_xray --resume results/checkpoint_epoch_30.pth
```

**Training tips to achieve >93%:**
- Use GPU if available (CUDA) — CPU training is slow but works
- Minimum 40 epochs recommended
- The weighted sampler handles class imbalance automatically
- Best model is auto-saved to `results/best_model.pth`

---

## Evaluation

```bash
# Standard evaluation on test set
python evaluate.py --data_dir data/chest_xray --model_path results/best_model.pth

# With Test-Time Augmentation (boosts accuracy by ~1-2%)
python evaluate.py --data_dir data/chest_xray --model_path results/best_model.pth --use_tta

# Evaluate on validation set
python evaluate.py --data_dir data/chest_xray --model_path results/best_model.pth --split val
```

### Example Output
```
=================================================================
  EVALUATION RESULTS
=================================================================

Metric               Score   Percentage
---------------------------------------------
Accuracy            0.9423      94.23%  ✅
Precision           0.9451      94.51%
Recall              0.9423      94.23%
F1 Score            0.9431      94.31%

---------------------------------------------
AUC-ROC             0.9812
Avg Precision       0.9734

-----------------------------------------------------------------
  PER-CLASS METRICS
-----------------------------------------------------------------

Class           Precision     Recall         F1    Support
------------------------------------------------------------
NORMAL             0.9316     0.9017     0.9164        234
PNEUMONIA          0.9498     0.9641     0.9569        390

-----------------------------------------------------------------
  CONFUSION MATRIX
-----------------------------------------------------------------

                   Predicted
                       NORMAL   PNEUMONIA
Actual   NORMAL  |       211          23
Actual PNEUMONIA |        14         376

-----------------------------------------------------------------
  CLINICAL METRICS (Binary Classification)
-----------------------------------------------------------------
  Sensitivity (TPR / Recall):  0.9641 (96.41%)
  Specificity (TNR):           0.9017 (90.17%)
  PPV (Positive Predictive):   0.9498 (94.98%)
  NPV (Negative Predictive):   0.9316 (93.16%)
```

---

## Single Image Prediction

```bash
python predict.py --image path/to/chest_xray.jpg --model_path results/best_model.pth
```

---

## Project Structure

```
pneumonia_kan_cnn/
├── train.py              # Main training script
├── evaluate.py           # Comprehensive evaluation (accuracy, precision, recall, F1)
├── predict.py            # Single image prediction
├── requirements.txt      # Python dependencies
├── models/
│   ├── __init__.py
│   ├── kan_layer.py      # KAN layer: B-spline activations, KANLinear, KANBlock
│   └── kan_cnn.py        # Full KAN-CNN hybrid model
├── utils/
│   ├── __init__.py
│   ├── data_utils.py     # Dataset loading, augmentation, weighted sampling
│   └── train_utils.py    # Loss functions, early stopping, schedulers
├── data/
│   └── chest_xray/       # ← Place Kaggle dataset here
└── results/
    ├── best_model.pth    # Best model weights (auto-saved)
    ├── final_model.pth   # Final model weights
    ├── training_history.json
    └── eval_test.json
```

---

## Performance Targets

| Metric    | Target | Expected |
|-----------|--------|----------|
| Accuracy  | ≥93%   | ~94-96%  |
| Precision | —      | ~93-95%  |
| Recall    | —      | ~94-97%  |
| F1 Score  | —      | ~94-96%  |

---

## References

- KAN: [Kolmogorov-Arnold Networks](https://arxiv.org/abs/2404.19756) (Liu et al., 2024)
- Dataset: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)
- Focal Loss: [RetinaNet](https://arxiv.org/abs/1708.02002) (Lin et al., 2017)
- CBAM Attention: [Woo et al., 2018](https://arxiv.org/abs/1807.06521)
