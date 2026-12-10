# Hierarchical Open-Set Image Classification (COMS 4776 / NNDL Project)

An end-to-end PyTorch framework for **hierarchical open-set animal image classification** across coarse superclasses (`bird`, `dog`, `reptile`, `novel`) and fine-grained subclasses (`87` seen species/breeds + `novel`). Designed to outperform the official `CLIP/B-32` course baseline on both seen-class accuracy and unseen/novel-class detection under strict open-set calibration.

---

## Key Highlights & Results

Evaluated on a leakage-free open-set validation split ($\mathcal{D}_{\text{val}}$, `1,119` base images + synthetic OOD superclass views), both backbones substantially outperform the official `CLIP/B-32` baseline:

| Metric | Official `CLIP/B-32` Baseline | ConvNeXt-Tiny (`convnext_tiny.fb_in22k`) | CLIP ViT-B/16 (`vit_base_patch16_clip_224.openai`) |
| :--- | :---: | :---: | :---: |
| **Super-class Cross-Entropy** ($\downarrow$) | `1.36` | `0.20` (`0.1981`) | **`0.17` (`0.1663`)** |
| **Sub-class Cross-Entropy** ($\downarrow$) | `4.44` | `0.30` (`0.3000`) | **`0.27` (`0.2734`)** |
| **Super-class Acc Overall** ($\uparrow$) | `80.42%` | `93.12%` | **`93.21%`** |
| **Super-class Acc Seen** ($\uparrow$) | **`99.14%`** | `93.42%` | `94.94%` |
| **Super-class Acc Unseen** ($\uparrow$) | `32.91%` | **`90.84%`** | `80.15%` |
| **Sub-class Acc Overall** ($\uparrow$) | `13.10%` | `87.85%` | **`90.53%`** |
| **Sub-class Acc Seen** ($\uparrow$) | `60.75%` | **`86.18%`** | `79.05%` |
| **Sub-class Acc Unseen** ($\uparrow$) | `0.24%` | `89.02%` | **`98.63%`** |

- **Sub-class Cross-Entropy** drops from `4.44` to **`0.27`** (a **16.4× reduction**).
- **Sub-class Unseen Accuracy** increases from `0.24%` to **`98.63%`** (+98.39 percentage points).
- **Sub-class Overall Accuracy** improves from `13.10%` to **`90.53%`** (+77.43 percentage points).

---

## Architecture & Methodology

The pipeline in [`train_and_benchmark.py`](train_and_benchmark.py) operates in three leakage-free stages:

### 1. Leakage-Free Open-Set Data Partitioning
Because the raw training set (`train_data.csv`, `6,288` images) contains only seen classes (`0..2` superclasses, `0..86` subclasses), `create_open_set_splits` (`seed=42`) partitions subclasses within each superclass into disjoint sets (`76%` seen, `12%` calibration-only novel, `12%` validation-only novel):
- **$\mathcal{D}_{\text{fit}}$ (`3,944` samples, `69` seen subclasses remapped to `0..68`)**: Used exclusively to train the backbone, adapters, classification heads, and PCA feature subspaces.
- **$\mathcal{D}_{\text{cal}}$ (`1,225` base samples)**: `476` held-out seen-subclass images + `749` calibration-only unseen-subclass images (relabeled as `novel`). Used strictly to optimize open-set calibration parameters.
- **$\mathcal{D}_{\text{val}}$ (`1,119` base samples)**: `522` held-out seen-subclass images + `597` validation-only unseen-subclass images (disjoint from $\mathcal{D}_{\text{cal}}$). Locked until final evaluation.
- **Synthetic Novel Superclass OOD Views**: On $\mathcal{D}_{\text{cal}}$ and $\mathcal{D}_{\text{val}}$, `12%` of samples (`simulate_novel_super_prob=0.12`) undergo color inversion, solarization, Gaussian blur ($\sigma \in [2.0, 4.0]$), and $2\times 2$ patch jigsaw permutation, and are relabeled to `(super = novel, sub = novel)` to calibrate and evaluate novel superclass rejection.

### 2. Model Architecture (`HierarchicalOpenSetModel`)
1. **Pretrained Vision Backbone (`timm`)**: Extracts base embedding $\mathbf{z} \in \mathbb{R}^{D}$ ($D = 768$). Supports both `convnext_tiny.fb_in22k` and `vit_base_patch16_clip_224.openai`.
2. **Hierarchical Residual Adapters (`ResidualAdapter`, $\alpha = 0.25$)**:
   - **Coarse Adapter**: $\mathbf{h}_{\text{sup}} = (1 - \alpha)\mathbf{z} + \alpha \cdot \text{MLP}_{\text{sup}}(\mathbf{z})$ (bottleneck `128`, `GELU`, `LayerNorm`).
   - **Fine Adapter** (conditioned on coarse representation): $\mathbf{h}_{\text{sub}} = (1 - \alpha)\mathbf{z} + \alpha \cdot \text{MLP}_{\text{sub}}([\mathbf{z}; \mathbf{h}_{\text{sup}}])$ (bottleneck `256`).
3. **Dual Classification Heads**:
   - **Superclass Head**: Linear projection $D \to K_{\text{sup}}$ (`3`) producing $\mathbf{l}_{\text{sup}}$.
   - **Cosine Subclass Head**: L2-normalized cosine similarity $\mathbf{l}_{\text{sub}} = s \cdot \langle \hat{\mathbf{h}}_{\text{sub}}, \hat{\mathbf{W}}_{\text{sub}} \rangle$ with learnable logit scale $s \in [1.0, 50.0]$ (initialized to `16.0`).

### 3. Stage 1 Training: Synchronized Mixup & Consistency Loss
- **Augmentations**: Bicubic resize (`128×128` for ConvNeXt, `224×224` for ViT), `RandomHorizontalFlip`, `RandAugment(num_ops=2, magnitude=7)`, and ImageNet normalization.
- **Synchronized Hierarchical Mixup (`alpha = 0.4`)**: Applies the exact same $\lambda \sim \text{Beta}(0.4, 0.4)$ to the image, superclass targets, and subclass targets to preserve coarse-to-fine probability marginalization. Disabled in the final 3 epochs so feature clusters sharpen for PCA fitting.
- **Composite Loss**:
  $$\mathcal{L} = \mathcal{L}_{\text{CE}}^{\text{soft}}(\mathbf{l}_{\text{sup}}, \tilde{\mathbf{y}}_{\text{sup}}) + 1.5\,\mathcal{L}_{\text{CE}}^{\text{soft}}(\mathbf{l}_{\text{sub}}, \tilde{\mathbf{y}}_{\text{sub}}) + 0.5\,\mathcal{L}_{\text{hier}}(\mathbf{l}_{\text{sup}}, \mathbf{l}_{\text{sub}}, \mathbf{M})$$
  where $\mathcal{L}_{\text{hier}}$ minimizes KL divergence between $\text{softmax}(\mathbf{l}_{\text{sup}})$ and $\mathbf{M}\,\text{softmax}(\mathbf{l}_{\text{sub}})$ via the binary taxonomy mask $\mathbf{M}$.

### 4. Stage 2 Calibration: Energy + ViM Virtual Novelty & Hierarchical Coupling
In `VirtualNoveltyCalibrator`:
1. **ViM PCA Subspace Residual**: Computes class-agnostic mean $\boldsymbol{\mu}_t$ and orthogonal complement projector $\mathbf{P}_t^\perp = \mathbf{I} - \mathbf{V}_{\text{principal}}\mathbf{V}_{\text{principal}}^\top$ from the top $60\%$ principal eigenvectors of $\mathcal{D}_{\text{fit}}$ features (`460` of `768` dims).
2. **Virtual Novelty Logit**:
   $$E_t(\mathbf{x}; T_t) = -T_t \log \sum_{k=1}^{K_t} \exp(l_{t,k} / T_t)$$
   $$l_{\text{novel}}^{(t)} = \gamma_t \Vert (\mathbf{h}_t - \boldsymbol{\mu}_t)\mathbf{P}_t^\perp \Vert_2 + \beta_t E_t(\mathbf{x}; T_t) + b_t$$
3. **Normalized Hierarchical Novelty Coupling**:
   $$\tilde{p}_{\text{sub}}(k) = (1 - p_{\text{sup}}(\text{novel}))\,p_{\text{sub}}(k) \quad (k < K_{\text{sub}}), \qquad \tilde{p}_{\text{sub}}(\text{novel}) = p_{\text{sup}}(\text{novel}) + (1 - p_{\text{sup}}(\text{novel}))\,p_{\text{sub}}(\text{novel})$$
   ensuring all $(K_{\text{sub}} + 1)$ probabilities sum strictly to `1`. The 8 scalar parameters $(\gamma_t, \beta_t, \log T_t, b_t)$ are calibrated on $\mathcal{D}_{\text{cal}}$ for `25` epochs with `Adam(lr=5e-2)`.

---

## Ablation Results

| Variant | Super CE ($\downarrow$) | Sub CE ($\downarrow$) | Super Acc Overall | Super Acc Unseen | Sub Acc Overall | Sub Acc Seen | Sub Acc Unseen |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ablation 1**: ConvNeXt-Tiny (`15 ep`, no adapters, no ViM, no coupling, no Mixup) | `0.22` | `0.34` | `93.48%` | `95.42%` | `90.53%` | `88.34%` | `92.07%` |
| **Full Model V1**: ConvNeXt-Tiny (`20 ep`, Adapters + ViM + Coupling + Mixup) | `0.20` | `0.30` | `93.12%` | `90.84%` | `87.85%` | `86.18%` | `89.02%` |
| **Full Model V1**: CLIP ViT-B/16 (`15 ep`, `224px`, Adapters + ViM + Coupling + Mixup) | **`0.17`** | **`0.27`** | **`93.21%`** | `80.15%` | **`90.53%`** | `79.05%` | **`98.63%`** |

---

## Repository Structure

```text
├── train_and_benchmark.py       # End-to-end 3-stage training, ViM/Energy calibration, and evaluation
├── generate_test_predictions.py # Batch inference script for competition test images
├── requirements.txt             # Python dependencies
├── PROJECT_CONTEXT.md           # Detailed technical context, learned scalars, and submission notes
├── simple_cnn_demo.ipynb        # Original course starter CNN notebook
├── train_data.csv               # Training metadata (6,288 rows: image, superclass, subclass, description)
├── superclass_mapping.csv       # Mapping for superclasses (0..3)
├── subclass_mapping.csv         # Mapping for subclasses (0..87)
├── example_test_predictions.csv # Sample competition submission format (12,377 rows)
└── submission_predictions.csv   # Generated predictions from ConvNeXt-Tiny checkpoint
```

*(Note: Raw image archives/folders `train_images/`, `test_images/`, `*.zip` and large model checkpoints `*.pt` are excluded via `.gitignore` due to GitHub file size limits.)*

---

## Quickstart & Usage

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Prepare Data
Place `train_data.csv` and the extracted `train_images/` directory inside `./data/` (or keep `train_data.csv` and `train_images/` in the project root — `load_raw_records` auto-detects both CSV and nested folder layouts).

### 3. Train & Benchmark Models
**Model 1 — ConvNeXt-Tiny (`128×128`, 20 epochs):**
```bash
python train_and_benchmark.py \
    --data_dir ./data \
    --backbone convnext_tiny.fb_in22k \
    --img_size 128 \
    --epochs 20 \
    --batch_size 64 \
    --lr 3e-4 \
    --save_checkpoint best_model.pt
```

**Model 2 — OpenAI CLIP ViT-B/16 (`224×224`, 15 epochs with gradient accumulation for 4 GB VRAM):**
```bash
python train_and_benchmark.py \
    --data_dir ./data \
    --backbone vit_base_patch16_clip_224.openai \
    --img_size 224 \
    --epochs 15 \
    --batch_size 32 \
    --accum_steps 2 \
    --lr 1e-4 \
    --save_checkpoint vit_clip_model.pt
```

### 4. Run Ablation Studies
```bash
# Ablation 1: Backbone + linear/cosine heads only (no adapters, energy only, no coupling, no Mixup)
python train_and_benchmark.py --data_dir ./data --no_adapters --no_vim --no_coupling --mixup_alpha 0.0 --epochs 15 --save_checkpoint ablation1.pt

# Ablation 2: + Hierarchical Residual Adapters, energy only
python train_and_benchmark.py --data_dir ./data --no_vim --no_coupling --mixup_alpha 0.0 --save_checkpoint ablation2.pt

# Ablation 3: + Energy & ViM PCA Residual Calibration
python train_and_benchmark.py --data_dir ./data --no_coupling --mixup_alpha 0.0 --save_checkpoint ablation3.pt
```

### 5. Generate Test Predictions
```bash
python generate_test_predictions.py \
    --checkpoint best_model.pt \
    --test_dir test_images \
    --output_csv submission_predictions.csv
```

> **Submission Mapping Note**: Because `create_open_set_splits` holds out 18 of 87 subclasses during open-set benchmarking, the resulting checkpoint predicts remapped indices `0..68` plus `69` (`novel`), whereas `subclass_mapping.csv` defines `0..86` plus `87` (`novel`). See [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md#6-known-issues--important-caveats-for-next-steps) for details before uploading to an evaluation server.
