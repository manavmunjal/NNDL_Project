# COMS 4776 Transfer Learning Competition — Project Context, Methods & Results

This document provides a complete, self-contained summary of the codebase, dataset setup, methodology, experimental runs, benchmark results, and known caveats in `d:\Project3` so it can be shared directly as context in another session.

---

## 1. Problem Overview & Official Baseline

The task is **hierarchical open-set image classification** with two taxonomy levels:
- **Superclasses** (`superclass_mapping.csv`): `0: bird`, `1: dog`, `2: reptile`, `3: novel`
- **Subclasses** (`subclass_mapping.csv`): `0..86` (87 fine-grained animal species/breeds) and `87: novel`

### Official `CLIP/B-32` Course Baseline (Reference Targets)
Hardcoded in `BASELINE_METRICS` inside `train_and_benchmark.py`:
- **Super-class Cross-Entropy** (lower is better): `1.36`
- **Sub-class Cross-Entropy** (lower is better): `4.44`
- **Super-class Acc Overall**: `80.42%` (Seen: `99.14%`, Unseen: `32.91%`)
- **Sub-class Acc Overall**: `13.10%` (Seen: `60.75%`, Unseen: `0.24%`)

---

## 2. Environment & Workspace Files

### Hardware & Environment
- **GPU**: NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM, CUDA 12.7 driver)
- **Virtual Environment**: `d:\Project3\.venv` (Python 3.12.11)
- **Key Packages**: `torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`, `timm==1.0.31`, `scikit-learn==1.9.1`, `pandas==3.1.1`, `pillow==13.0.0`, `tqdm==4.70.1`

### Repository Layout (`d:\Project3\`)
- `train_and_benchmark.py` — End-to-end leakage-free open-set splitting, Stage 1 training, Stage 2 PCA subspace fitting & virtual novelty calibration, and Stage 3 evaluation.
- `generate_test_predictions.py` — Batch inference script producing `submission_predictions.csv` from a saved checkpoint.
- `data/train_data.csv` & `data/train_images/` — 6,288 training images (`0.jpg` etc.) across 3 seen superclasses (`0`: 1,850, `1`: 2,084, `2`: 2,354) and 87 seen subclasses (`0..86`).
- `test_images/` — Extracted 11,180 `.jpg` test images from `test_images.zip`.
- `superclass_mapping.csv`, `subclass_mapping.csv`, `example_test_predictions.csv` (12,377 rows), `simple_cnn_demo.ipynb`.
- **Saved Checkpoints & Outputs**:
  - `best_model.pt` — Full Model V1 (`convnext_tiny.fb_in22k`, 20 epochs).
  - `ablation1.pt` — Ablation 1 (`convnext_tiny.fb_in22k`, 15 epochs, `--no_adapters --no_vim --no_coupling --mixup_alpha 0.0`).
  - `vit_clip_model.pt` — Full Model V1 with CLIP ViT-B/16 (`vit_base_patch16_clip_224.openai`, 15 epochs).
  - `submission_predictions.csv` — 12,377-row CSV generated from `best_model.pt` (see Section 6 for important mapping caveats).

---

## 3. Methodology (`train_and_benchmark.py`)

### A. Leakage-Free Open-Set Data Partitioning (`create_open_set_splits`, `seed=42`)
Because `train_data.csv` contains only seen classes (`0..2` superclasses, `0..86` subclasses), subclasses within each superclass are split into disjoint class sets (`12%` cal-only novel, `12%` val-only novel, `76%` seen). Seen subclasses (`K_sub = 69`, remapped to `0..68`) are then split `80% / 10% / 10%` across images:
- **$\mathcal{D}_{\text{fit}}$ (`3,944` samples)**: Seen classes only (`69` subclasses). Used for model training and PCA subspace extraction.
- **$\mathcal{D}_{\text{cal}}$ (`1,225` base samples)**: `476` held-out seen-subclass images + `749` cal-only unseen-subclass images (relabeled to `novel_sub_idx = 69`). Used exclusively to optimize virtual novelty calibration parameters.
- **$\mathcal{D}_{\text{val}}$ (`1,119` base samples)**: `522` held-out seen-subclass images + `597` val-only unseen-subclass images (disjoint from $\mathcal{D}_{\text{cal}}$). Kept locked for final evaluation.
- **Synthetic Novel Superclass OOD Views**: On $\mathcal{D}_{\text{cal}}$ and $\mathcal{D}_{\text{val}}$, `HierarchicalDataset` applies `simulate_novel_super_prob = 0.12`, transforming each selected image with `RandomInvert(p=1.0)` + `RandomSolarize(threshold=128.0, p=1.0)` + `GaussianBlur(kernel_size=9, sigma=(2.0, 4.0))` + $2\times 2$ patch jigsaw permutation, relabeling it to `(super = 3, sub = 69, is_seen_super = False, is_seen_sub = False)`.

### B. Model Architecture (`HierarchicalOpenSetModel`)
1. **Pretrained Backbone**: `timm.create_model(backbone_name, pretrained=True, num_classes=0)` producing feature vector $\mathbf{z} \in \mathbb{R}^{D}$ ($D = 768$ for both `convnext_tiny.fb_in22k` and `vit_base_patch16_clip_224.openai`).
2. **Hierarchical Residual Adapters (`ResidualAdapter`, $\alpha = 0.25$)**:
   - Coarse adapter: $\mathbf{h}_{\text{sup}} = (1 - \alpha)\mathbf{z} + \alpha \cdot \text{MLP}_{\text{sup}}(\mathbf{z})$ (bottleneck dim `128`, `GELU`, `LayerNorm`).
   - Fine adapter conditioned on coarse representation: $\mathbf{h}_{\text{sub}} = (1 - \alpha)\mathbf{z} + \alpha \cdot \text{MLP}_{\text{sub}}([\mathbf{z}; \mathbf{h}_{\text{sup}}])$ (input dim `2D`, bottleneck dim `256`).
   - When `--no_adapters` is passed, $\mathbf{h}_{\text{sup}} = \mathbf{h}_{\text{sub}} = \mathbf{z}$.
3. **Classification Heads**:
   - **Superclass Head (`head_sup`)**: Linear layer $D \to K_{\text{sup}}$ (`3`), outputting $\mathbf{l}_{\text{sup}}$.
   - **Subclass Cosine Head (`sub_weight`, `logit_scale`)**: $\mathbf{l}_{\text{sub}} = s \cdot \langle \hat{\mathbf{h}}_{\text{sub}}, \hat{\mathbf{W}}_{\text{sub}} \rangle$ with L2-normalized features/weights and learnable scale $s$ initialized to `16.0` and clamped to `[1.0, 50.0]`.

### C. Stage 1 Training Objective & Augmentation
- **Data Augmentation (`train_tf`)**: Bicubic resize (`128x128` for ConvNeXt, `224x224` for ViT), `RandomHorizontalFlip()`, `RandAugment(num_ops=2, magnitude=7)`, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Synchronized Hierarchical Mixup (`alpha = 0.4`)**: Uses a single $\lambda \sim \text{Beta}(\alpha, \alpha)$ across image, superclass one-hot, and subclass one-hot targets to preserve coarse-to-fine marginalization. Automatically disabled (`current_mixup = 0.0`) for the **last 3 epochs** so feature clusters sharpen prior to PCA fitting.
- **Composite Loss**:
  $$\mathcal{L} = \mathcal{L}_{\text{CE}}^{\text{soft}}(\mathbf{l}_{\text{sup}}, \tilde{\mathbf{y}}_{\text{sup}}) + 1.5\,\mathcal{L}_{\text{CE}}^{\text{soft}}(\mathbf{l}_{\text{sub}}, \tilde{\mathbf{y}}_{\text{sub}}) + 0.5\,\mathcal{L}_{\text{hier}}(\mathbf{l}_{\text{sup}}, \mathbf{l}_{\text{sub}}, \mathbf{M})$$
  where `label_smoothing=0.05` and $\mathcal{L}_{\text{hier}}$ is `F.kl_div` between $\log \text{softmax}(\mathbf{l}_{\text{sup}})$ and $\mathbf{M}\,\text{softmax}(\mathbf{l}_{\text{sub}})$ using binary taxonomy mask $\mathbf{M} \in \{0,1\}^{K_{\text{sup}} \times K_{\text{sub}}}$.
- **Optimization**: `AdamW` (`weight_decay=1e-2`), backbone lr $= 0.1 \times \text{lr}$, adapters & heads lr $= \text{lr}$, `CosineAnnealingLR(T_max=epochs)`, CUDA AMP (`GradScaler` + `autocast`).

### D. Stage 2 Open-Set Calibration (`VirtualNoveltyCalibrator`)
1. **ViM PCA Subspace Fitting (`fit_pca_subspace`, `subspace_ratio=0.6`)**:
   - On clean $\mathcal{D}_{\text{fit}}$ features (`eval_tf`), computes empirical means $\boldsymbol{\mu}_t$ and covariance eigendecomposition for $t \in \{\text{sup}, \text{sub}\}$, keeping the top $60\%$ eigenvectors (`subspace_dim = 460` for $D=768$) to form orthogonal complement projector $\mathbf{P}_t^\perp = \mathbf{I} - \mathbf{V}_{\text{principal}}\mathbf{V}_{\text{principal}}^\top$.
2. **Virtual Novelty Logit**:
   For level $t \in \{\text{sup}, \text{sub}\}$ with clamped temperature $T_t = \exp(\log T_t) \in [0.1, 10.0]$:
   $$E_t(\mathbf{x}; T_t) = -T_t \log \sum_{k=1}^{K_t} \exp(l_{t,k} / T_t)$$
   $$l_{\text{novel}}^{(t)} = \gamma_t \Vert (\mathbf{h}_t - \boldsymbol{\mu}_t)\mathbf{P}_t^\perp \Vert_2 + \beta_t E_t(\mathbf{x}; T_t) + b_t$$
   Augmented logits $[\mathbf{l}_t / T_t,\; l_{\text{novel}}^{(t)}]$ pass through softmax to yield $\mathbf{p}_{\text{sup}} \in \Delta^{3}$ and $\mathbf{p}_{\text{sub}} \in \Delta^{K_{\text{sub}}}$.
   *(When `--no_vim` is passed, the residual norm term is `0.0`.)*
3. **Normalized Hierarchical Novelty Coupling (`coupled_probabilities`)**:
   $$\tilde{p}_{\text{sub}}(k) = (1 - p_{\text{sup}}(\text{novel}))\,p_{\text{sub}}(k) \quad (k < K_{\text{sub}}), \qquad \tilde{p}_{\text{sub}}(\text{novel}) = p_{\text{sup}}(\text{novel}) + (1 - p_{\text{sup}}(\text{novel}))\,p_{\text{sub}}(\text{novel})$$
   *(Disabled when `--no_coupling` is passed.)*
4. **Calibration Optimization**: Freezes backbone/adapters/heads and optimizes the 8 scalar parameters $(\gamma_{\text{sup}}, \beta_{\text{sup}}, \log T_{\text{sup}}, b_{\text{sup}}, \gamma_{\text{sub}}, \beta_{\text{sub}}, \log T_{\text{sub}}, b_{\text{sub}})$ on $\mathcal{D}_{\text{cal}}$ for `25` epochs with `Adam(lr=5e-2)` minimizing `NLL(p_sup, y_sup) + NLL(p_sub, y_sub)`.

---

## 4. Experimental Runs & Benchmark Results ($\mathcal{D}_{\text{val}}$, 1,119 samples)

Three runs have been executed and saved as checkpoints:

| Metric | Official `CLIP/B-32` Baseline | Run 1: ConvNeXt-Tiny Full (`best_model.pt`) | Run 2: ConvNeXt-Tiny Ablation 1 (`ablation1.pt`) | Run 3: CLIP ViT-B/16 Full (`vit_clip_model.pt`) |
| :--- | :---: | :---: | :---: | :---: |
| **Backbone** | CLIP/B-32 | `convnext_tiny.fb_in22k` | `convnext_tiny.fb_in22k` | `vit_base_patch16_clip_224.openai` |
| **Config** | Baseline | `128px`, 20 ep, `lr=3e-4`, `bs=64`, Mixup `0.4`, Adapters+ViM+Coupling | `128px`, 15 ep, `lr=3e-4`, `bs=64`, Mixup `0.0`, `--no_adapters --no_vim --no_coupling` | `224px`, 15 ep, `lr=1e-4`, `bs=32` (`accum=2`), Mixup `0.4`, Adapters+ViM+Coupling |
| **Super CE** ($\downarrow$) | `1.36` | `0.1981` (`0.20`) | `0.2185` (`0.22`) | **`0.1663` (`0.17`)** |
| **Sub CE** ($\downarrow$) | `4.44` | `0.3000` (`0.30`) | `0.3396` (`0.34`) | **`0.2734` (`0.27`)** |
| **Super Acc Overall** ($\uparrow$) | `80.42%` | `93.12%` | **`93.48%`** | `93.21%` |
| **Super Acc Seen** ($\uparrow$) | **`99.14%`** | `93.42%` | `93.22%` | `94.94%` |
| **Super Acc Unseen** ($\uparrow$) | `32.91%` | `90.84%` | **`95.42%`** | `80.15%` |
| **Sub Acc Overall** ($\uparrow$) | `13.10%` | `87.85%` | **`90.53%`** | **`90.53%`** |
| **Sub Acc Seen** ($\uparrow$) | `60.75%` | `86.18%` | **`88.34%`** | `79.05%` |
| **Sub Acc Unseen** ($\uparrow$) | `0.24%` | `89.02%` | `92.07%` | **`98.63%`** |

### Learned Calibrator Scalars (Extracted from Saved Checkpoints)
- **`best_model.pt`**: `gamma_sup=3.4027`, `beta_sup=0.2099`, `log_T_sup=-1.29`, `b_sup=-0.0802` | `gamma_sub=4.7782`, `beta_sub=-0.3741`, `log_T_sub=-0.7398`, `b_sub=4.0724`
- **`ablation1.pt`**: `gamma_sup=1.0`, `beta_sup=-0.921`, `log_T_sup=-1.6628`, `b_sup=6.4652` | `gamma_sub=1.0`, `beta_sub=-1.1839`, `log_T_sub=-0.7766`, `b_sub=5.93`
- **`vit_clip_model.pt`**: `gamma_sup=2.3252`, `beta_sup=0.5814`, `log_T_sup=-0.7992`, `b_sup=-5.5483` | `gamma_sub=2.9689`, `beta_sub=-0.0011`, `log_T_sub=-0.4421`, `b_sub=1.868`

### Stage 1 Final Epoch Train Loss
- `best_model.pt` (Epoch 20): `0.8308`
- `ablation1.pt` (Epoch 15): `0.8446`
- `vit_clip_model.pt` (Epoch 15): `0.8312`

---

## 5. Pending Ablations (If Completing Table 1)
To finish the remaining ablations from the original plan (same 15- or 20-epoch settings on `convnext_tiny.fb_in22k`):
- **Ablation 2 (+ Hierarchical Residual Adapters, Energy Only)**:
  ```powershell
  .\.venv\Scripts\python.exe train_and_benchmark.py --data_dir ./data --no_vim --no_coupling --mixup_alpha 0.0 --save_checkpoint ablation2.pt
  ```
- **Ablation 3 (+ Energy & ViM PCA Residual Calibration)**:
  ```powershell
  .\.venv\Scripts\python.exe train_and_benchmark.py --data_dir ./data --no_coupling --mixup_alpha 0.0 --save_checkpoint ablation3.pt
  ```

---

## 6. Known Issues & Important Caveats for Next Steps

1. **Test Submission Index Remapping (`generate_test_predictions.py` / `submission_predictions.csv`)**:
   - Because `create_open_set_splits` holds out 18 of the 87 subclasses for open-set calibration/validation, the trained model's subclass head predicts indices `0..68` (the 69 seen subclasses) plus `69` (`novel`).
   - However, `subclass_mapping.csv` expects original indices `0..86` and `87` for `novel`.
   - `generate_test_predictions.py` currently writes the model's raw `0..69` indices directly into `submission_predictions.csv` without inverting `sub_remap` back to `0..86` or mapping `69 -> 87`. Additionally, in `submission_predictions.csv`, `9,725` of `12,377` rows were predicted as `69`.
   - **Recommended next step before competition upload**: Either (a) retrain on all 87 seen subclasses (carrying over calibrated novelty parameters or using K-fold calibration) and map novel to `87`, or (b) invert `sub_remap` for `0..68 -> original 0..86` and map `69 -> 87` (noting that the 18 held-out training subclasses cannot be predicted as seen classes unless retrained on all 87).
2. **Test Image Count Mismatch (`example_test_predictions.csv` vs. `test_images.zip`)**:
   - `example_test_predictions.csv` lists `12,377` image IDs (`0.jpg` .. `12376.jpg`), whereas `test_images.zip` contains `11,180` valid `.jpg` files (`0.jpg` .. `11179.jpg`).
   - `generate_test_predictions.py` defaults the missing `1,197` filenames (`11180.jpg` .. `12376.jpg`) to `(superclass_index=3, subclass_index=69)`. If submitting, verify whether the grading server expects `subclass_index=87` (`novel`) or only evaluates on the `11,180` provided test images.
3. **Evaluation Uses Synthetic OOD for Novel Superclasses**:
   - Because `train_data.csv` has no true `superclass = 3 (novel)` examples, `Super-class Acc Unseen` on $\mathcal{D}_{\text{val}}$ is measured using the synthetic inverted/solarized/blurred/jigsaw views (`simulate_novel_super_prob = 0.12`), whereas `Sub-class Acc Unseen` is evaluated on real held-out animal species plus those synthetic OOD views.
4. **Ablation 1 Epoch Count Difference**:
   - `ablation1.pt` ran for `15` epochs with `mixup_alpha=0.0`, whereas `best_model.pt` ran for `20` epochs with `mixup_alpha=0.4`. Comparing them at matched epoch budgets (or matching `--epochs 20`) will make Table 1 strictly apples-to-apples.
