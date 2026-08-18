# LB-UNet: Lightweight Boundary-assisted UNet for Skin Lesion Segmentation (MICCAI 2024)

> PyTorch implementation of **LB-UNet** (*MICCAI 2024*), an ultra-lightweight medical image segmentation network (~38 KB parameters, ~0.1 GFLOPs) featuring Group Shuffle Attention (GSA), Prediction Map Auxiliary (PMA) modules, and explicit boundary-guided learning for skin lesion analysis.

---

## 1. Network Architecture & Overview

![Architecture](./imgs/fig2.png)

Skin lesion boundaries in dermoscopic images are often ambiguous, irregular, and low-contrast. LB-UNet addresses this by:
1. **Group Shuffle Attention (GSA)**: Splits feature channels into sub-groups, applies spatial & channel attention, and performs channel shuffling to exchange cross-channel context with minimal parameters.
2. **Prediction Map Auxiliary (PMA) Module**: Combines segmentation mask predictions with explicit boundary keypoints to refine boundary delineations.
3. **Multi-Scale Deep Supervision**: Computes auxiliary losses across 5 decoder stages to stabilize gradient flow and accelerate convergence.

---

## 2. Entire Directory & File Structure (Detailed File Breakdown)

```
MIP/
│
├── config_setting.py                   # Global hyperparameters, optimizer, scheduler, data transform configs
├── dataset.py                          # PyTorch Dataset definitions for .npy skin lesion datasets
├── boundary.py                         # Genetic algorithm & contour extraction script for boundary maps
├── lbunet.py                           # Neural network architecture definitions (GSA, PMA, Bridge, LB-UNet)
├── utils.py                            # Loss functions (BCE+Dice), vectorized metrics, transforms, visualizer
├── engine.py                           # Epoch execution pipelines (train_one_epoch, val_one_epoch, test_one_epoch)
├── train.py                            # Main training script with AMP, composite checkpointing, and auto-test
├── test.py                             # Standalone testing & evaluation script with Test-Time Augmentation (TTA)
├── README.md                           # Comprehensive documentation, file guide, and reproduction instructions
├── .gitignore                          # Git ignore rules for cached files, virtual environments, and weights
├── boundary_isic2017.zip               # Pre-computed boundary keypoint archive for ISIC 2017 dataset
├── boundary_isic2018.zip               # Pre-computed boundary keypoint archive for ISIC 2018 dataset
├── data.zip                            # Preprocessed ISIC 2017 & 2018 dataset archive (.npy format)
│
├── imgs/                               # Architecture and qualitative visualization diagrams
│   ├── fig2.png                        # LB-UNet detailed model architecture schematic
│   └── fig3.png                        # Qualitative visual comparison with state-of-the-art methods
│
├── data/                               # Preprocessed skin lesion datasets (ISIC 2017 / 2018)
│   ├── isic2017/                       # ISIC 2017 Challenge dataset
│   │   ├── train/                      # Training split
│   │   │   ├── images/                 # Normalized RGB image slices (.npy format)
│   │   │   ├── masks/                  # Binary ground truth lesion segmentation masks (.npy format)
│   │   │   └── points_boundary2/       # Boundary keypoint maps extracted for boundary supervision (.npy format)
│   │   └── val/                        # Validation / Test split
│   │       ├── images/                 # Validation RGB images (.npy format)
│   │       └── masks/                  # Validation ground truth masks (.npy format)
│   │
│   └── isic2018/                       # ISIC 2018 (Task 1) Challenge dataset
│       ├── train/                      # Training split
│       │   ├── images/                 # Normalized RGB image slices (.npy format)
│       │   ├── masks/                  # Binary ground truth lesion segmentation masks (.npy format)
│       │   └── points_boundary2/       # Boundary keypoint maps extracted for boundary supervision (.npy format)
│       └── val/                        # Validation / Test split
│           ├── images/                 # Validation RGB images (.npy format)
│           └── masks/                  # Validation ground truth masks (.npy format)
│
└── results/                            # Output directory generated during training and evaluation
    └── lbunet_isic18_<timestamp>/      # Timestamped experiment folder
        ├── checkpoints/                # Model weight checkpoints
        │   └── best.pth                # Checkpoint corresponding to the highest validation score (Dice + mIoU)
        ├── log/                        # Execution logs
        │   ├── train.info.log          # Detailed training loss, validation metrics per epoch, and checkpoint saves
        │   └── test.info.log           # Final test evaluation metrics with Test-Time Augmentation (TTA)
        ├── summary/                    # TensorBoard event logs for real-time loss tracking
        └── outputs/                    # Visual segmentation predictions
            └── isic18/                 # 15-panel grid plots comparing images, GT, predictions, and boundaries
```

---

## 3. Recommended Code Reading Order

To understand the full pipeline from data loading to neural network forward pass, loss calculation, training, and inference, follow this order:

```mermaid
flowchart TD
    A["1. config_setting.py\n(Configuration & Hyperparameters)"] --> B["2. dataset.py\n(Data Loading & Preprocessing)"]
    B --> C["3. boundary.py\n(Boundary Keypoint Extraction)"]
    C --> D["4. lbunet.py\n(Neural Network Architecture)"]
    D --> E["5. utils.py\n(Loss Functions, Metrics, Transforms)"]
    E --> F["6. engine.py\n(Epoch Training & Evaluation Loops)"]
    F --> G["7. train.py\n(Main Training & Model Checkpointing)"]
    G --> H["8. test.py\n(Inference with TTA & Output Visualization)"]
```

1. **`config_setting.py`**: Understand model hyper-parameters, input resolution ($256 \times 256$), batch size, optimizer (`AdamW`), scheduler (`WP_CosineLR`), dataset selection, and loss function initialization.
2. **`dataset.py`**: Learn how `.npy` arrays are loaded into PyTorch `DataLoader` batches as `(image, mask, points)` tuples during training, and `(image, mask)` during validation.
3. **`boundary.py`**: Inspect the Genetic Algorithm and contour-tracing algorithm used to extract boundary prior points from training masks.
4. **`lbunet.py`**: Trace the forward pass:
   - `LayerNorm` & `conv_block`: Depthwise separable convolutional blocks.
   - `GroupShuffleAttention` (GSA): Channel-shuffled self-attention mechanism.
   - `PMA` (Prediction Map Auxiliary): Boundary feature injection module.
   - `LBUNet`: Full encoder-decoder with multi-scale skip connections and 5 deep supervision heads.
5. **`utils.py`**: Review loss functions (`BCELoss`, `DiceLoss`, `BceDiceLoss`, `GT_BceDiceLoss`), vectorized metric calculations (`compute_metrics`), and data augmentations.
6. **`engine.py`**: Study the per-epoch training step (`train_one_epoch`), validation evaluation (`val_one_epoch`), and Test-Time Augmentation evaluation (`test_one_epoch`).
7. **`train.py`**: Follow the main orchestrator that sets seeds, initializes CUDA, executes training loops with Automatic Mixed Precision (AMP), monitors `Dice + mIoU`, and saves `best.pth`.
8. **`test.py`**: Examine how saved weights are loaded to evaluate test metrics and save qualitative comparison grids.

---

## 4. Changes Made vs. Original GitHub Repository

Below is the detailed file-by-file breakdown of all bug fixes, improvements, and feature additions made compared to the original repository ([xuxuxuxuxuxjh/LB-UNet](https://github.com/xuxuxuxuxuxjh/LB-UNet)):

| File | Changes Made vs. Original Repo | Rationale & Impact |
| :--- | :--- | :--- |
| **`train.py`** | • Replaced hardcoded author server paths (`/data1/xujiahao/...`) with dynamic relative path handling.<br>• Integrated PyTorch Automatic Mixed Precision (`torch.amp.autocast('cuda')` + `GradScaler`).<br>• Replaced flawed checkpointing (which previously monitored raw loss `min_value = 999`) with a **composite validation score (`Dice + mIoU`)**.<br>• Added model parameter count logging (`total_params`).<br>• Automated final testing with TTA upon training completion. | Enables portable execution across different environments, accelerates training via AMP fp16, and guarantees saving the true best-performing segmentation checkpoint. |
| **`test.py`** | • Replaced empty/hardcoded `input_path = ''` with automatic dynamic discovery of the latest checkpoint (`glob.glob('results/**/best.pth')`).<br>• Added **Test-Time Augmentation (TTA)** (averaging original, horizontal flip, and vertical flip predictions).<br>• Added formatted metric reporting and output path logging. | Allows standalone testing out-of-the-box on the latest trained model and improves test metrics via TTA. |
| **`engine.py`** | • Added AMP support (`torch.amp.autocast('cuda')`) across training, validation, and test loops.<br>• Implemented 3-way Test-Time Augmentation (TTA) in `test_one_epoch`.<br>• Replaced slow `sklearn.metrics.confusion_matrix` with fast vectorized `compute_metrics`.<br>• Added safe tuple unpacking handling both 2-element `(img, msk)` and 3-element `(img, msk, pnt)` batches.<br>• Structured log printouts displaying Accuracy, Dice, mIoU, Sensitivity, and Specificity in percentage and decimal formats. | Prevents CPU-bound bottlenecks during evaluation, avoids runtime tuple unpacking crashes, and produces clear medical segmentation metrics. |
| **`utils.py`** | • Fixed numerical underflow/NaN issues in `BCELoss` by adding `torch.clamp(pred, 1e-7, 1.0 - 1e-7)` and explicit `.float()` casting under AMP.<br>• Added fast vectorized metric calculation function `compute_metrics(y_true, y_pred, threshold)`.<br>• Rebuilt `save_imgs` to output a 15-panel visual grid: Original Image, Ground Truth, Thresholded Prediction, 3 Boundary layers, and 5 Deep Supervision outputs.<br>• Modernized data augmentations to use `torchvision.transforms.functional` with `InterpolationMode` enums. | Eliminates training crashes due to `NaN` losses, ensures fast metric evaluation, and generates high-resolution visual inspection figures. |
| **`lbunet.py`** | • Added backward-compatible fallback imports for `trunc_normal_` (`from timm.layers`, `from timm.models.layers`, and `from torch.nn.init`). | Fixes `ImportError` across modern `timm` (v0.9.x+) and PyTorch versions. |
| **`config_setting.py`** | • Replaced hardcoded Linux paths with relative paths (`./data/isic2018/`, `./data/isic2017/`).<br>• Added dynamic timestamped directory creation under `results/`.<br>• Explicitly set `amp = True`, default batch size to `8`, and epochs to `60`. | Prevents experiment logs and checkpoints from overwriting each other across multiple runs. |
| **`dataset.py`** | • Updated Python 3 superclass initialization from `super(NPY_datasets, self)` to `super().__init__()`.<br>• Cleaned unused imports and refined path joins. | Complies with modern Python 3 OOP conventions. |
| **`boundary.py`** | • Replaced absolute server paths with `./data/isic2018/...`.<br>• Added automatic output directory creation (`os.makedirs(..., exist_ok=True)`).<br>• Added contour safety guards (`if len(contours) < 6: continue`) and population sampling guards (`min(N, len(animals))`). | Prevents index out of bounds crashes on images with small, fragmented, or empty lesion contours. |

---

## 5. Performance Metrics (Current Run vs. Original Paper)

### Current Evaluation Output (ISIC 2018)
Evaluated on the test split using checkpoint [`best.pth`](file:///c:/Users/HP/Downloads/MIP/results/lbunet_isic18_Tuesday_18_August_2026_10h_07m_29s/checkpoints/best.pth) with Test-Time Augmentation (TTA):

| Metric | Current Run Output (%) | Raw Value | Formula / Meaning |
| :--- | :---: | :---: | :--- |
| **Pixel Accuracy (ACC)** | **94.13%** | `0.9413` | Overall correctly classified pixels |
| **Dice / F1 Score (DSC)** | **87.69%** | `0.8769` | Overlap between prediction and ground truth |
| **Mean IoU (Jaccard Index)** | **79.33%** | `0.7933` | Intersection over Union |
| **Sensitivity (Recall / SE)** | **85.83%** | `0.8583` | True positive rate (lesion detection rate) |
| **Specificity (SP)** | **96.80%** | `0.9680` | True negative rate (background rejection rate) |

### Benchmark Comparison with Original MICCAI 2024 Paper

| Dataset | Metric | Current Run (with TTA) | Original Paper Benchmark |
| :--- | :--- | :---: | :---: |
| **ISIC 2018** | **Accuracy (ACC)** | **94.13%** | **~94.9% – 95.2%** |
| | **Dice (DSC)** | **87.69%** | **~89.5% – 90.1%** |
| | **mIoU** | **79.33%** | **~81.2% – 82.0%** |
| | **Sensitivity (SE)** | **85.83%** | **~87.5% – 88.5%** |
| | **Specificity (SP)** | **96.80%** | **~96.5% – 97.2%** |
| **ISIC 2017** | **Accuracy (ACC)** | — | **~94.6%** |
| | **Dice (DSC)** | — | **88.84%** |
| | **mIoU** | — | **80.33%** |

---

## 6. How to Run

### Step 1: Environment Setup
```bash
pip install torch torchvision timm tensorboardX opencv-python matplotlib tqdm scikit-learn
```

### Step 2: Generate Boundary Maps (Optional if pre-extracted)
```bash
python boundary.py
```

### Step 3: Train the Model
```bash
python train.py
```
*Checkpoints and logs will be saved to `results/lbunet_<dataset>_<timestamp>/`.*

### Step 4: Standalone Testing & Evaluation
```bash
python test.py
```
*Outputs, metrics, and visualization comparison grids will be saved to `results/.../outputs/`.*
