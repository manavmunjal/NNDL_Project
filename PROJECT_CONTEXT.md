# COMS 4776 Transfer Learning Competition — Final Project & Session Context

This document captures the complete, verified state of `d:\Project3` after completing all ablations, Model V1, Model V2, the V1 + V2 Ensemble, all leave-one-superclass-out rotations, and the final 87-subclass test submissions.

---

## 1. Problem Overview & Official Baseline

- **Task**: Hierarchical open-set animal image classification across coarse superclasses (`0: bird`, `1: dog`, `2: reptile`, `3: novel`) and fine-grained subclasses (`0..86` seen species/breeds, `87: novel`).
- **Training Data**: `train_data.csv` + `data/train_images/` (`6,288` images across `3` superclasses — `0: 1,850`, `1: 2,084`, `2: 2,354` — and `87` subclasses `0..86`).
- **Test Data**: `test_images/` contains `11,180` contiguous `.jpg` images (`0.jpg..11179.jpg`). *(Note: `example_test_predictions.csv` lists `12,377` rows `0.jpg..12376.jpg`, so `11180.jpg..12376.jpg` do not exist in `test_images.zip`.)*

### Official `CLIP/B-32` Baseline Targets
- **Super-class Cross-Entropy** ($\downarrow$): `1.36` | **Sub-class Cross-Entropy** ($\downarrow$): `4.44`
- **Super-class Acc Overall**: `80.42%` (Seen: `99.14%`, Unseen: `32.91%`)
- **Sub-class Acc Overall**: `13.10%` (Seen: `60.75%`, Unseen: `0.24%`)

---

## 2. Environment & Production Pipeline (`final_submission_pipeline.py`)

- **GPU / Env**: NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4,096 MB` VRAM, CUDA 12.7), `d:\Project3\.venv` (Python 3.12.11, `torch==2.6.0+cu124`, `timm==1.0.31`).
- **3-Phase Pipeline**:
  1. **Phase A (Leakage-Free Open-Set Benchmark & Calibration)**:
     - Standard open-set split (`D_fit = 3,585`, `D_cal = 1,629`, `D_val = 1,559`, `63` seen subclasses + `24` disjoint held-out subclasses + deterministic `18%` synthetic OOD views), or real leave-one-superclass-out rotations (`--superclass_rotations` / `--holdout_superclass {0,1,2}`).
     - Stage 1 trains Model V1 (`HierarchicalOpenSetModelV1`) and/or Model V2 (`DecoupledDualEncoderModelV2`) with `AdamW` (`10×` smaller LR on pretrained backbones), `RandAugment(2, 7)`, `RandomHorizontalFlip`, Synchronized Hierarchical Mixup ($\alpha=0.4$) + CutMix (`--cutmix_prob 0.5`, disabled in last 4 epochs), and Eq. (1) loss ($\mathcal{L}_{\text{CE}}^{\text{sup}} + 1.5\,\mathcal{L}_{\text{CE}}^{\text{sub}} + 0.5\,\mathcal{L}_{\text{hier}}$).
     - Stage 2 fits z-scored ViM PCA subspaces (`subspace_ratio=0.6`) on `D_fit` and calibrates Energy + ViM novelty parameters $(\gamma_t, \beta_t, \log T_t, b_t)$ on `D_cal` (`300` Adam steps, `lr=5e-2`) with Eq. (3) Normalized Hierarchical Novelty Coupling.
  2. **Phase B (Full 87-Subclass Retrain & Margin-Shift Alignment)**:
     - Retrains across all `87` original subclasses (`0..86`) (`5%` stratified anchor), fits 87-class PCA subspaces, and aligns novelty bias via seen-margin transfer: $b_{87} = b_{63} + (m_{\text{dst}} - m_{\text{src}})$.
  3. **Phase C (TTA Inference & Verified Export)**:
     - Runs horizontal-flip TTA on all `11,180` test images, checks probability sums (`= 1.0`), zero NaNs, and `0..3` / `0..87` ranges, and exports `submission_predictions.csv` + `submission_probabilities.csv`.

---

## 3. All Verified Experimental Results (`final_submission_pipeline.py`, `224px`)

### A. Main Models (`20` epochs, Locked `D_val = 1,559`)
| Run / Model | Super CE ($\downarrow$) | Sub CE ($\downarrow$) | Super Acc (All / Seen / Unseen) | Sub Acc (All / Seen / Unseen) |
| :--- | :---: | :---: | :---: | :---: |
| **`CLIP/B-32` Official Baseline** | `1.36` | `4.44` | `80.42% / 99.14% / 32.91%` | `13.10% / 60.75% / 0.24%` |
| **`outputs_v1`** (Model V1 `convnext_tiny.fb_in22k`, Mixup only) | `0.1859` | `0.3868` | `92.11% / 94.10% / 81.01%` | `80.95% / 79.79% / 81.46%` |
| **`outputs_ensemble` V1** (`vit_base_patch16_clip_224.openai` + CutMix) | `0.2796` | `0.3565` | `90.38% / 92.13% / 80.59%` | `83.19% / 76.42% / 86.16%` |
| **`outputs_ensemble` V2** (`CLIP ViT-B/16` + `ConvNeXt-Small` + CutMix) | **`0.1279`** | `0.3546` | **`95.64% / 96.07% / 93.25%`** | **`85.70%` / `76.84%` / `89.58%`** |
| **`outputs_ensemble` V1 + V2 Ensemble** (+ CutMix + Mixup) | `0.1569` | **`0.3247`** | `93.52% / 94.18% / 89.87%` | `85.44%` / **`78.32%`** / `88.56%` |

- **Phase B Anchor 87-Subclass Accuracy**:
  - `outputs_v1`: **`97.95%`** (Margin shift: Super `b: -0.115 -> 1.837`, Sub `b: 9.161 -> 9.935`)
  - `outputs_ensemble` V1: **`98.97%`** (Margin shift: Super `b: -1.781 -> 0.866`, Sub `b: 7.384 -> 8.557`)
  - `outputs_ensemble` V2: **`98.97%`** (Margin shift: Super `b: -1.174 -> 0.547`, Sub `b: 6.360 -> 7.093`)
- **Final Ensemble Submission (`submission_predictions.csv` & `outputs_ensemble/submission_predictions.csv`)**:
  - `11,180` rows, `0` nulls, range `0..3` / `0..87`
  - Superclass distribution: `{0: 3317, 1: 2980, 2: 2052, 3 (novel): 2831 (25.3%)}`
  - Subclass `novel (87)`: `9,132 / 11,180 (81.7%)`, unique seen subclasses predicted: `54 / 87`.

### B. Leave-One-Superclass-Out Rotations (`15` epochs, CutMix + Mixup)
| Folder / Rotation | Super CE ($\downarrow$) | Sub CE ($\downarrow$) | Super Acc (All / Seen / Unseen) | Sub Acc (All / Seen / Unseen) |
| :--- | :---: | :---: | :---: | :---: |
| **`rotations_v1` — `bird`** | `0.0108` | `0.1507` | `99.79% / 99.56% / 100.00%` | `94.05% / 81.53% / 96.81%` |
| **`rotations_v1` — `dog`** | `0.0046` | `0.1079` | `99.80% / 99.54% / 100.00%` | `96.19% / 87.08% / 97.99%` |
| **`rotations_v1` — `reptile`** | `0.0132` | `0.1758` | `99.62% / 99.41% / 99.76%` | `91.36% / 82.59% / 92.78%` |
| **`rotations_v1` — Mean** | **`0.0095`** | **`0.1448`** | **`99.74% / 99.50% / 99.92%`** | **`93.87% / 83.73% / 95.86%`** |
| **`rotations_v2` — `bird`** | `0.0626` | `0.1757` | `98.10% / 99.78% / 96.67%` | `92.47% / 79.83% / 95.25%` |
| **`rotations_v2` — `dog`** | `0.0312` | `0.1148` | `98.88% / 99.89% / 98.08%` | `95.73% / 85.23% / 97.81%` |
| **`rotations_v2` — `reptile`** | `0.1002` | `0.1541` | `95.65% / 97.15% / 94.65%` | `94.46% / 75.43% / 97.56%` |
| **`rotations_v2` — Mean** | **`0.0647`** | **`0.1482`** | **`97.55% / 98.94% / 96.47%`** | **`94.22% / 80.16% / 96.87%`** |

### C. Table 1 Ablations (`convnext_tiny.fb_in22k`, `20` epochs, `D_val = 1,559`)
| Folder / Variant | Super CE ($\downarrow$) | Sub CE ($\downarrow$) | Super Acc (All / Seen / Unseen) | Sub Acc (All / Seen / Unseen) |
| :--- | :---: | :---: | :---: | :---: |
| **`abl_1`** (No adapters, no mixup/hier/coupling, MSP) | `0.2880` | `0.4336` | `89.29% / 92.66% / 70.46%` | `82.87% / 76.21% / 85.79%` |
| **`abl_2`** (+ Adapters, no mixup/hier/coupling, MSP) | `0.3581` | `0.4481` | `86.72% / 93.65% / 48.10%` | `83.26% / 81.26% / 84.13%` |
| **`abl_3`** (+ Adapters, Energy+ViM, no mixup/hier/coupling) | `0.3482` | `0.4551` | `92.56% / 91.98% / 95.78%` | `81.46% / 75.79% / 83.95%` |
| **`abl_energy`** (+ Mixup/Hier/Coupling, Energy-only) | `0.2681` | `0.4051` | `87.68% / 98.94% / 24.89%` | `80.44% / 78.32% / 81.37%` |
| **`abl_vim`** (+ Mixup/Hier/Coupling, ViM-only) | `0.1919` | `0.3914` | `92.50% / 94.25% / 82.70%` | `81.21% / 77.68% / 82.75%` |
| **`abl_nocoupling`** (+ Mixup+CutMix+Hier+Energy+ViM, no coupling) | `0.1927` | `0.4872` | `92.24% / 93.34% / 86.08%` | `78.83% / 72.42% / 81.64%` |
| **`outputs_v1`** (Full Model V1: Adapters + Mixup + Hier + Energy+ViM + Coupling) | **`0.1859`** | **`0.3868`** | `92.11% / 94.10% / 81.01%` | **`80.95%` / `79.79%` / `81.46%`** |
