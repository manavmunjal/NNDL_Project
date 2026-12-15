"""
COMS 4776 / NNDL Final Submission, Open-Set Benchmark, and Ablation Pipeline.

Implements Model V1 (Shared Backbone + Hierarchical Residual Adapters), Model V2
(Decoupled Dual-Encoder), V1+V2 Ensemble, Stage 2 Energy + z-scored ViM Virtual
Novelty Calibration, Eq. (3) Normalized Hierarchical Novelty Coupling, Phase B
full 87-subclass retraining with seen-margin bias transfer, and TTA inference.
"""

import os
import re
import glob
import json
import random
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm

# =====================================================================
# 1. CONSTANTS, BASELINE METRICS & REPRODUCIBILITY
# =====================================================================
OFFICIAL_NUM_SUPER_SEEN = 3   # 0, 1, 2 (novel = 3)
OFFICIAL_NUM_SUB_SEEN = 87    # 0..86   (novel = 87)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

BASELINE_METRICS = {
    "super_ce": 1.36,
    "sub_ce": 4.44,
    "super_acc_overall": 80.42,
    "super_acc_seen": 99.14,
    "super_acc_unseen": 32.91,
    "sub_acc_overall": 13.10,
    "sub_acc_seen": 60.75,
    "sub_acc_unseen": 0.24,
}


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def natural_sort_key(text: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


# =====================================================================
# 2. DATASETS, ROBUST FILE LOADING & LEAKAGE-FREE SPLITS
# =====================================================================
class HierarchicalDataset(Dataset):
    def __init__(self, samples, transform=None, img_size=224):
        self.samples = samples
        self.transform = transform
        self.ood_transform = transforms.Compose([
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomInvert(p=1.0),
            transforms.RandomSolarize(threshold=128.0, p=1.0),
            transforms.GaussianBlur(kernel_size=9, sigma=(2.5, 4.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img = Image.open(item["path"]).convert("RGB")
        super_y = item["super_label"]
        sub_y = item["sub_label"]
        seen_super = item["is_seen_super"]
        seen_sub = item["is_seen_sub"]

        if item.get("is_synthetic_ood", False):
            # Deterministic jigsaw + photometric corruption for novel superclass proxy
            x = self.ood_transform(img)
            c, h, w = x.shape
            hh, ww = h // 2, w // 2
            patches = [
                x[:, :hh, :ww],
                x[:, :hh, ww : 2 * ww],
                x[:, hh : 2 * hh, :ww],
                x[:, hh : 2 * hh, ww : 2 * ww],
            ]
            # Fixed permutation keyed by idx so D_val is 100% deterministic
            perm = [3, 1, 2, 0] if (idx % 2 == 0) else [2, 3, 0, 1]
            top = torch.cat([patches[perm[0]], patches[perm[1]]], dim=2)
            bot = torch.cat([patches[perm[2]], patches[perm[3]]], dim=2)
            x = torch.cat([top, bot], dim=1)
        else:
            x = self.transform(img) if self.transform else transforms.ToTensor()(img)

        return (
            x,
            torch.tensor(super_y, dtype=torch.long),
            torch.tensor(sub_y, dtype=torch.long),
            torch.tensor(seen_super, dtype=torch.bool),
            torch.tensor(seen_sub, dtype=torch.bool),
        )


class TestImageDataset(Dataset):
    def __init__(self, test_items, transform):
        self.test_items = test_items  # list of (filename, full_path)
        self.transform = transform

    def __len__(self):
        return len(self.test_items)

    def __getitem__(self, idx):
        fname, path = self.test_items[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), fname


def _find_col(df, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(f"Could not find any of {candidates} in columns: {list(df.columns)}")


def _index_image_files(root_dirs):
    """
    Builds case-insensitive lookup maps (basename & stem -> full path) across candidate folders.

    Earlier roots win: train and test images share basenames (0.jpg, 1.jpg, ...), so a later,
    broader root must never overwrite a hit from an earlier, more specific one.
    """
    by_name, by_stem = {}, {}
    for d in root_dirs:
        if not os.path.isdir(d):
            continue
        for dirpath, _, filenames in os.walk(d):
            for fn in filenames:
                ext = os.path.splitext(fn)[1].lower()
                if ext in IMAGE_EXTS:
                    full = os.path.join(dirpath, fn)
                    by_name.setdefault(fn, full)
                    by_name.setdefault(fn.lower(), full)
                    stem = os.path.splitext(fn)[0]
                    by_stem.setdefault(stem, full)
                    by_stem.setdefault(stem.lower(), full)
    return by_name, by_stem


def load_train_records(data_dir):
    """
    Loads training records preserving exact original superclass (0..2) and subclass (0..86) IDs.
    Supports train_data.csv (+ train_images/) or nested folder train/<super>/<sub/>*.
    """
    csv_candidates = [
        os.path.join(data_dir, "train_data.csv"),
        os.path.join(data_dir, "train.csv"),
        "train_data.csv",
    ]
    csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)

    if csv_path is not None:
        df = pd.read_csv(csv_path)
        img_col = _find_col(df, ["image", "filename", "file", "img", "id"])
        sup_col = _find_col(df, ["superclass_index", "superclass", "super_class", "super_label"])
        sub_col = _find_col(df, ["subclass_index", "subclass", "sub_class", "sub_label"])

        # Only fall back to the broad data_dir walk when no dedicated train folder exists,
        # otherwise sibling test_images/ (same basenames) silently shadows the training set.
        train_roots = [
            os.path.join(data_dir, "train_images"),
            os.path.join(data_dir, "train"),
            "train_images",
        ]
        if not any(os.path.isdir(d) for d in train_roots):
            train_roots.append(data_dir)
        by_name, by_stem = _index_image_files(train_roots)

        records = []
        missing = []
        for _, row in df.iterrows():
            raw_name = str(row[img_col]).strip()
            path = (
                raw_name if os.path.exists(raw_name)
                else by_name.get(raw_name)
                or by_name.get(os.path.basename(raw_name))
                or by_name.get(os.path.basename(raw_name).lower())
                or by_stem.get(os.path.splitext(os.path.basename(raw_name))[0].lower())
            )
            if path is None:
                missing.append(raw_name)
                continue
            records.append({
                "path": path,
                "raw_super": int(row[sup_col]),
                "raw_sub": int(row[sub_col]),
            })

        if missing:
            raise FileNotFoundError(
                f"{len(missing)} training images from {csv_path} not found. Examples: {missing[:5]}"
            )
        return records

    # Fallback: folder-based dataset
    train_root = os.path.join(data_dir, "train")
    if not os.path.isdir(train_root):
        raise FileNotFoundError(f"Could not find train_data.csv or {train_root} in {data_dir}")

    super_names = sorted(
        [d for d in os.listdir(train_root) if os.path.isdir(os.path.join(train_root, d))],
        key=natural_sort_key,
    )
    records = []
    temp_items = []
    sub_names = set()
    for s_idx, s_name in enumerate(super_names):
        s_dir = os.path.join(train_root, s_name)
        for sub_name in sorted(os.listdir(s_dir), key=natural_sort_key):
            sub_dir = os.path.join(s_dir, sub_name)
            if not os.path.isdir(sub_dir):
                continue
            full_sub = f"{s_name}/{sub_name}"
            sub_names.add(full_sub)
            for fn in sorted(os.listdir(sub_dir), key=natural_sort_key):
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    temp_items.append((os.path.join(sub_dir, fn), s_idx, full_sub))

    sub_to_idx = {name: i for i, name in enumerate(sorted(sub_names, key=natural_sort_key))}
    for path, s_idx, sub_name in temp_items:
        records.append({"path": path, "raw_super": s_idx, "raw_sub": sub_to_idx[sub_name]})
    return records


def load_test_items(data_dir, test_dir_override=None):
    """
    Loads ALL test images without dropping any filename.
    If sample_submission.csv or test_data.csv exists, preserves its exact row order and filename format.
    """
    if test_dir_override:
        search_dirs = [test_dir_override]
    else:
        candidates = [
            os.path.join(data_dir, "test_images"),
            os.path.join(data_dir, "test"),
            os.path.join(os.path.dirname(os.path.abspath(data_dir)), "test_images"),
            "test_images",
            "test",
        ]
        # Keep first matching existing directory to avoid duplicates
        existing = [d for d in candidates if os.path.isdir(d)]
        search_dirs = [existing[0]] if existing else []

    if not search_dirs:
        raise FileNotFoundError(f"Could not find test_images/ or test/ inside {data_dir} or workspace root")

    by_name, by_stem = _index_image_files(search_dirs)

    # Check if a template CSV specifies exact test filenames / columns
    template_df = None
    template_img_col = None
    for csv_name in ["sample_submission.csv", "test_data.csv", "test.csv"]:
        csv_path = os.path.join(data_dir, csv_name)
        if os.path.exists(csv_path):
            template_df = pd.read_csv(csv_path)
            template_img_col = _find_col(template_df, ["image", "filename", "file", "img", "id"])
            print(f"Using exact test file list from {csv_path} ({len(template_df)} rows).")
            break

    if template_df is not None:
        test_items = []
        missing = []
        for raw_name in template_df[template_img_col].astype(str):
            raw_clean = raw_name.strip()
            base = os.path.basename(raw_clean)
            path = (
                by_name.get(base)
                or by_name.get(base.lower())
                or by_stem.get(os.path.splitext(base)[0].lower())
            )
            if path is None:
                missing.append(raw_clean)
            else:
                test_items.append((raw_clean, path))
        if missing:
            raise FileNotFoundError(
                f"CRITICAL: {len(missing)} test images listed in CSV are missing on disk! "
                f"Examples: {missing[:10]}"
            )
        return test_items, template_df, template_img_col

    # Otherwise collect every single image file in the test directory, naturally sorted
    all_files = []
    for d in search_dirs:
        for dirpath, _, filenames in os.walk(d):
            for fn in filenames:
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    all_files.append((fn, os.path.join(dirpath, fn)))
    # Deduplicate by basename and sort naturally (0.jpg, 1.jpg, ..., 10.jpg, ...)
    unique = {fn: full for fn, full in all_files}
    test_items = [(fn, unique[fn]) for fn in sorted(unique.keys(), key=natural_sort_key)]
    print(f"Discovered {len(test_items)} test images in {search_dirs[0]}.")
    return test_items, None, "image"


def load_external_ood_paths(ood_dir):
    if not ood_dir or not os.path.isdir(ood_dir):
        return []
    paths = []
    for dirpath, _, filenames in os.walk(ood_dir):
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                paths.append(os.path.join(dirpath, fn))
    return sorted(paths)


def create_open_set_splits(records, ood_paths=None, seed=42, holdout_superclass=None):
    """
    Phase A leakage-free splits:
      - If holdout_superclass is None:
          - D_fit: ~75% of subclasses (80% of their images) -> contiguous 0..K_sub_seen-1
          - D_cal: 10% seen images + ~12.5% held-out subclasses (novel sub) + novel superclass proxy
          - D_val: 10% seen images + ~12.5% DISJOINT held-out subclasses (novel sub) + novel superclass proxy
      - If holdout_superclass in {0, 1, 2}:
          - Leave-one-superclass-out rotation: ALL images of holdout_superclass are excluded from D_fit
            and split across D_cal (50% of its subclasses) and D_val (50% disjoint subclasses) as REAL
            novel-superclass & novel-subclass examples (no synthetic OOD needed).
    """
    rng = random.Random(seed)
    super_to_subs = {}
    for r in records:
        super_to_subs.setdefault(r["raw_super"], set()).add(r["raw_sub"])

    if holdout_superclass is not None:
        seen_super_list = sorted([s for s in super_to_subs.keys() if s != holdout_superclass])
    else:
        seen_super_list = sorted(super_to_subs.keys())
    super_remap = {old: new for new, old in enumerate(seen_super_list)}

    seen_subs, cal_novel_subs, val_novel_subs = set(), set(), set()
    for s_idx in seen_super_list:
        subs = sorted(super_to_subs[s_idx])
        rng.shuffle(subs)
        n = len(subs)
        n_cal = max(1, int(round(0.125 * n)))
        n_val = max(1, int(round(0.125 * n)))
        cal_novel_subs.update(subs[:n_cal])
        val_novel_subs.update(subs[n_cal : n_cal + n_val])
        seen_subs.update(subs[n_cal + n_val :])

    holdout_cal_subs, holdout_val_subs = set(), set()
    if holdout_superclass is not None:
        h_subs = sorted(super_to_subs[holdout_superclass])
        rng.shuffle(h_subs)
        mid = max(1, len(h_subs) // 2)
        holdout_cal_subs.update(h_subs[:mid])
        holdout_val_subs.update(h_subs[mid:])

    seen_sub_list = sorted(seen_subs)
    sub_remap = {old: new for new, old in enumerate(seen_sub_list)}
    K_sup = len(seen_super_list)
    K_sub = len(seen_sub_list)
    novel_sup_idx = K_sup
    novel_sub_idx = K_sub

    taxonomy_mask = torch.zeros(K_sup, K_sub)
    for r in records:
        if r["raw_super"] in super_remap and r["raw_sub"] in sub_remap:
            taxonomy_mask[super_remap[r["raw_super"]], sub_remap[r["raw_sub"]]] = 1.0

    sub_to_records = {}
    for r in records:
        sub_to_records.setdefault(r["raw_sub"], []).append(r)

    fit_s, cal_s, val_s = [], [], []
    for raw_sub in sorted(sub_to_records.keys()):
        items = list(sub_to_records[raw_sub])
        rng.shuffle(items)
        if raw_sub in holdout_cal_subs:
            for it in items:
                cal_s.append({
                    "path": it["path"],
                    "super_label": novel_sup_idx,
                    "sub_label": novel_sub_idx,
                    "is_seen_super": False,
                    "is_seen_sub": False,
                    "is_synthetic_ood": False,
                })
        elif raw_sub in holdout_val_subs:
            for it in items:
                val_s.append({
                    "path": it["path"],
                    "super_label": novel_sup_idx,
                    "sub_label": novel_sub_idx,
                    "is_seen_super": False,
                    "is_seen_sub": False,
                    "is_synthetic_ood": False,
                })
        elif raw_sub in seen_subs:
            n = len(items)
            n_fit = max(1, int(0.80 * n))
            n_cal = max(1, int(0.10 * n))
            for i, it in enumerate(items):
                entry = {
                    "path": it["path"],
                    "super_label": super_remap[it["raw_super"]],
                    "sub_label": sub_remap[raw_sub],
                    "is_seen_super": True,
                    "is_seen_sub": True,
                    "is_synthetic_ood": False,
                }
                if i < n_fit:
                    fit_s.append(entry)
                elif i < n_fit + n_cal:
                    cal_s.append(entry)
                else:
                    val_s.append(entry)
        elif raw_sub in cal_novel_subs:
            for it in items:
                cal_s.append({
                    "path": it["path"],
                    "super_label": super_remap[it["raw_super"]],
                    "sub_label": novel_sub_idx,
                    "is_seen_super": True,
                    "is_seen_sub": False,
                    "is_synthetic_ood": False,
                })
        elif raw_sub in val_novel_subs:
            for it in items:
                val_s.append({
                    "path": it["path"],
                    "super_label": super_remap[it["raw_super"]],
                    "sub_label": novel_sub_idx,
                    "is_seen_super": True,
                    "is_seen_sub": False,
                    "is_synthetic_ood": False,
                })

    # Add novel-superclass proxy only when no real superclass is held out
    if holdout_superclass is None:
        n_ood_cal = max(40, int(0.18 * len(cal_s)))
        n_ood_val = max(40, int(0.18 * len(val_s)))

        if ood_paths and len(ood_paths) >= (n_ood_cal + n_ood_val):
            ood_shuffled = list(ood_paths)
            rng.shuffle(ood_shuffled)
            for p in ood_shuffled[:n_ood_cal]:
                cal_s.append({
                    "path": p, "super_label": novel_sup_idx, "sub_label": novel_sub_idx,
                    "is_seen_super": False, "is_seen_sub": False, "is_synthetic_ood": False,
                })
            for p in ood_shuffled[n_ood_cal : n_ood_cal + n_ood_val]:
                val_s.append({
                    "path": p, "super_label": novel_sup_idx, "sub_label": novel_sub_idx,
                    "is_seen_super": False, "is_seen_sub": False, "is_synthetic_ood": False,
                })
        else:
            cal_seen_pool = [x for x in cal_s if x["is_seen_sub"]]
            val_seen_pool = [x for x in val_s if x["is_seen_sub"]]
            for i in range(n_ood_cal):
                src = cal_seen_pool[i % len(cal_seen_pool)]
                cal_s.append({
                    "path": src["path"], "super_label": novel_sup_idx, "sub_label": novel_sub_idx,
                    "is_seen_super": False, "is_seen_sub": False, "is_synthetic_ood": True,
                })
            for i in range(n_ood_val):
                src = val_seen_pool[i % len(val_seen_pool)]
                val_s.append({
                    "path": src["path"], "super_label": novel_sup_idx, "sub_label": novel_sub_idx,
                    "is_seen_super": False, "is_seen_sub": False, "is_synthetic_ood": True,
                })

    return fit_s, cal_s, val_s, taxonomy_mask, K_sup, K_sub


def create_full_production_split(records, anchor_frac=0.05, seed=42):
    """
    Phase B full-data split covering ALL 87 original subclasses (0..86) with NO index remapping.
    Holds out 5% stratified images across all 87 subclasses as D_anchor solely for:
      1) Best-checkpoint monitoring on all 87 subclasses
      2) Scale-aligned seen-margin transfer (b_87 = b_63 + (m_87 - m_63))
    """
    rng = random.Random(seed)
    max_sup = max(r["raw_super"] for r in records)
    max_sub = max(r["raw_sub"] for r in records)
    K_sup = max(OFFICIAL_NUM_SUPER_SEEN, max_sup + 1)
    K_sub = max(OFFICIAL_NUM_SUB_SEEN, max_sub + 1)

    taxonomy_mask = torch.zeros(K_sup, K_sub)
    sub_to_records = {}
    for r in records:
        taxonomy_mask[r["raw_super"], r["raw_sub"]] = 1.0
        sub_to_records.setdefault(r["raw_sub"], []).append(r)

    full_train, anchor_val = [], []
    for raw_sub in sorted(sub_to_records.keys()):
        items = list(sub_to_records[raw_sub])
        rng.shuffle(items)
        n = len(items)
        n_anchor = max(1, int(round(anchor_frac * n))) if n >= 3 else 0
        for i, it in enumerate(items):
            entry = {
                "path": it["path"],
                "super_label": it["raw_super"],
                "sub_label": it["raw_sub"],
                "is_seen_super": True,
                "is_seen_sub": True,
                "is_synthetic_ood": False,
            }
            if i < n_anchor:
                anchor_val.append(entry)
            else:
                full_train.append(entry)

    # Verify every single original subclass is present in full_train
    trained_subs = {x["sub_label"] for x in full_train}
    expected_subs = {r["raw_sub"] for r in records}
    assert trained_subs == expected_subs, (
        f"Missing subclasses in full train! Expected {len(expected_subs)}, got {len(trained_subs)}"
    )
    return full_train, anchor_val, taxonomy_mask, K_sup, K_sub


# =====================================================================
# 3. ARCHITECTURES: MODEL V1 (SHARED + ADAPTERS) & MODEL V2 (DUAL-ENCODER)
# =====================================================================
class ResidualAdapter(nn.Module):
    def __init__(self, in_dim, out_dim, bottleneck_dim=128, alpha=0.25):
        super().__init__()
        self.alpha = alpha
        self.down = nn.Linear(in_dim, bottleneck_dim)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(bottleneck_dim)
        self.up = nn.Linear(bottleneck_dim, out_dim)

    def forward(self, x, base_skip):
        return (1.0 - self.alpha) * base_skip + self.alpha * self.up(self.norm(self.act(self.down(x))))


class HierarchicalOpenSetModelV1(nn.Module):
    """Model V1: Shared Backbone + Hierarchical Residual Adapters + Cosine Sub-head."""
    def __init__(self, backbone_name, num_super, num_sub, alpha=0.25, use_adapters=True, grad_checkpointing=False, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)
        feat_dim = self.backbone.num_features
        self.feat_dim_sup = feat_dim
        self.feat_dim_sub = feat_dim
        self.use_adapters = use_adapters

        if use_adapters:
            self.adapter_sup = ResidualAdapter(feat_dim, feat_dim, bottleneck_dim=128, alpha=alpha)
            self.adapter_sub = ResidualAdapter(feat_dim * 2, feat_dim, bottleneck_dim=256, alpha=alpha)
        else:
            self.adapter_sup = None
            self.adapter_sub = None

        self.head_sup = nn.Linear(feat_dim, num_super)
        self.sub_weight = nn.Parameter(torch.randn(num_sub, feat_dim))
        nn.init.xavier_uniform_(self.sub_weight)
        self.logit_scale = nn.Parameter(torch.tensor(16.0))

    def forward(self, x):
        z = self.backbone(x)
        if self.use_adapters:
            h_sup = self.adapter_sup(z, z)
            h_sub = self.adapter_sub(torch.cat([z, h_sup], dim=-1), z)
        else:
            h_sup, h_sub = z, z

        l_sup = self.head_sup(h_sup)
        h_sub_norm = F.normalize(h_sub, p=2, dim=-1)
        w_sub_norm = F.normalize(self.sub_weight, p=2, dim=-1)
        l_sub = self.logit_scale.clamp(1.0, 50.0) * F.linear(h_sub_norm, w_sub_norm)
        return l_sup, l_sub, h_sup, h_sub

    def param_groups(self, lr):
        groups = [{"params": self.backbone.parameters(), "lr": lr * 0.1}]
        head_params = list(self.head_sup.parameters()) + [self.sub_weight, self.logit_scale]
        if self.use_adapters:
            head_params += list(self.adapter_sup.parameters()) + list(self.adapter_sub.parameters())
        groups.append({"params": head_params, "lr": lr})
        return groups


class DecoupledDualEncoderModelV2(nn.Module):
    """Model V2: Independent Coarse Super-class Encoder & Fine-Grained Sub-class Encoder."""
    def __init__(
        self,
        backbone_sup_name,
        backbone_sub_name,
        num_super,
        num_sub,
        drop_rate=0.2,
        grad_checkpointing=False,
        freeze_sup_backbone=False,
        pretrained=True,
    ):
        super().__init__()
        self.freeze_sup_backbone = freeze_sup_backbone
        self.backbone_sup = timm.create_model(
            backbone_sup_name, pretrained=pretrained, num_classes=0, drop_rate=drop_rate
        )
        if freeze_sup_backbone:
            for p in self.backbone_sup.parameters():
                p.requires_grad = False
            self.backbone_sup.eval()
        elif grad_checkpointing and hasattr(self.backbone_sup, "set_grad_checkpointing"):
            self.backbone_sup.set_grad_checkpointing(True)
        self.feat_dim_sup = self.backbone_sup.num_features
        self.norm_sup = nn.LayerNorm(self.feat_dim_sup)
        self.head_sup = nn.Linear(self.feat_dim_sup, num_super)

        self.backbone_sub = timm.create_model(
            backbone_sub_name, pretrained=pretrained, num_classes=0, drop_rate=drop_rate
        )
        if grad_checkpointing and hasattr(self.backbone_sub, "set_grad_checkpointing"):
            self.backbone_sub.set_grad_checkpointing(True)
        self.feat_dim_sub = self.backbone_sub.num_features
        self.neck_sub = nn.Sequential(
            nn.Linear(self.feat_dim_sub, self.feat_dim_sub),
            nn.GELU(),
            nn.LayerNorm(self.feat_dim_sub),
        )
        self.sub_weight = nn.Parameter(torch.randn(num_sub, self.feat_dim_sub))
        nn.init.xavier_uniform_(self.sub_weight)
        self.logit_scale = nn.Parameter(torch.tensor(16.0))

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_sup_backbone:
            self.backbone_sup.eval()
        return self

    def forward(self, x):
        if self.freeze_sup_backbone:
            with torch.no_grad():
                z_sup = self.backbone_sup(x)
        else:
            z_sup = self.backbone_sup(x)
        h_sup = self.norm_sup(z_sup)
        l_sup = self.head_sup(h_sup)

        z_sub = self.backbone_sub(x)
        h_sub = z_sub + 0.25 * self.neck_sub(z_sub)
        h_sub_norm = F.normalize(h_sub, p=2, dim=-1)
        w_sub_norm = F.normalize(self.sub_weight, p=2, dim=-1)
        l_sub = self.logit_scale.clamp(1.0, 50.0) * F.linear(h_sub_norm, w_sub_norm)
        return l_sup, l_sub, h_sup, h_sub

    def param_groups(self, lr):
        groups = []
        if not self.freeze_sup_backbone:
            groups.append({"params": self.backbone_sup.parameters(), "lr": lr * 0.1})
        groups.extend([
            {"params": self.backbone_sub.parameters(), "lr": lr * 0.1},
            {"params": list(self.norm_sup.parameters()) + list(self.head_sup.parameters()), "lr": lr},
            {"params": list(self.neck_sub.parameters()) + [self.sub_weight, self.logit_scale], "lr": lr},
        ])
        return groups


# =====================================================================
# 4. LOSSES & SYNCHRONIZED HIERARCHICAL MIXUP
# =====================================================================
def synchronized_hierarchical_mixup(x, y_sup, y_sub, num_super, num_sub, alpha=0.4):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[idx]
    y_sup_oh = F.one_hot(y_sup, num_classes=num_super).float()
    y_sub_oh = F.one_hot(y_sub, num_classes=num_sub).float()
    mixed_y_sup = lam * y_sup_oh + (1.0 - lam) * y_sup_oh[idx]
    mixed_y_sub = lam * y_sub_oh + (1.0 - lam) * y_sub_oh[idx]
    return mixed_x, mixed_y_sup, mixed_y_sub


def synchronized_hierarchical_cutmix(x, y_sup, y_sub, num_super, num_sub, alpha=1.0):
    lam_raw = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    _, _, h, w = x.size()
    idx = torch.randperm(x.size(0), device=x.device)

    cut_rat = np.sqrt(max(0.0, 1.0 - lam_raw))
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)
    cx = np.random.randint(w)
    cy = np.random.randint(h)

    x1 = int(np.clip(cx - cut_w // 2, 0, w))
    y1 = int(np.clip(cy - cut_h // 2, 0, h))
    x2 = int(np.clip(cx + cut_w // 2, 0, w))
    y2 = int(np.clip(cy + cut_h // 2, 0, h))

    mixed_x = x.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))

    y_sup_oh = F.one_hot(y_sup, num_classes=num_super).float()
    y_sub_oh = F.one_hot(y_sub, num_classes=num_sub).float()
    mixed_y_sup = lam * y_sup_oh + (1.0 - lam) * y_sup_oh[idx]
    mixed_y_sub = lam * y_sub_oh + (1.0 - lam) * y_sub_oh[idx]
    return mixed_x, mixed_y_sup, mixed_y_sub


def soft_cross_entropy(logits, soft_targets, label_smoothing=0.05):
    num_classes = logits.size(-1)
    smoothed = (1.0 - label_smoothing) * soft_targets + label_smoothing / num_classes
    return -(smoothed * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def hierarchical_consistency_loss(l_sup, l_sub, taxonomy_mask, detach_sup=False):
    p_sub = F.softmax(l_sub, dim=-1)
    p_sup_from_sub = torch.matmul(p_sub, taxonomy_mask.t()).clamp(min=1e-7)
    log_p_sup = F.log_softmax(l_sup.detach() if detach_sup else l_sup, dim=-1)
    return F.kl_div(log_p_sup, p_sup_from_sub, reduction="batchmean")


# =====================================================================
# 5. STAGE 2: VIRTUAL NOVELTY LOGIT CALIBRATOR & TRANSFER ALIGNMENT
# =====================================================================
class VirtualNoveltyCalibrator(nn.Module):
    """
    Proposal Eq. (2) & Eq. (3) with z-scored PCA residuals for clean 63->87 transfer:
      E_t(x; T_t) = -T_t * logsumexp(l_t / T_t)
      l_novel^{(t)} = gamma_t * z_score(||P_t^perp (h_t - mu_t)||_2) + beta_t * E_t(x; T_t) + b_t
      p_t = Softmax([l_t / T_t || l_novel^{(t)}])
    """
    def __init__(
        self,
        feat_dim_sup,
        feat_dim_sub,
        subspace_ratio=0.6,
        subspace_ratio_sup=None,
        subspace_ratio_sub=None,
        ood_mode="full",
        use_coupling=True,
    ):
        super().__init__()
        r_sup = subspace_ratio if subspace_ratio_sup is None else subspace_ratio_sup
        r_sub = subspace_ratio if subspace_ratio_sub is None else subspace_ratio_sub
        self.subspace_dim_sup = max(1, int(feat_dim_sup * r_sup))
        self.subspace_dim_sub = max(1, int(feat_dim_sub * r_sub))
        self.ood_mode = ood_mode
        self.use_coupling = use_coupling

        self.register_buffer("mu_sup", torch.zeros(1, feat_dim_sup))
        self.register_buffer("P_perp_sup", torch.eye(feat_dim_sup))
        self.register_buffer("res_mean_sup", torch.tensor(0.0))
        self.register_buffer("res_std_sup", torch.tensor(1.0))

        self.register_buffer("mu_sub", torch.zeros(1, feat_dim_sub))
        self.register_buffer("P_perp_sub", torch.eye(feat_dim_sub))
        self.register_buffer("res_mean_sub", torch.tensor(0.0))
        self.register_buffer("res_std_sub", torch.tensor(1.0))

        # Raw unconstrained parameters (softplus guarantees gamma >= 0, beta >= 0)
        self.raw_gamma_sup = nn.Parameter(torch.tensor(0.0))
        self.raw_beta_sup = nn.Parameter(torch.tensor(0.0))
        self.log_T_sup = nn.Parameter(torch.tensor(0.0))
        self.b_sup = nn.Parameter(torch.tensor(-2.0))

        self.raw_gamma_sub = nn.Parameter(torch.tensor(0.0))
        self.raw_beta_sub = nn.Parameter(torch.tensor(0.0))
        self.log_T_sub = nn.Parameter(torch.tensor(0.0))
        self.b_sub = nn.Parameter(torch.tensor(-1.0))

    @torch.no_grad()
    def fit_pca_subspace(self, H_sup, H_sub):
        for name, H, s_dim in [
            ("sup", H_sup.float(), self.subspace_dim_sup),
            ("sub", H_sub.float(), self.subspace_dim_sub),
        ]:
            mu = H.mean(dim=0, keepdim=True)
            H_c = H - mu
            cov = (H_c.t() @ H_c) / max(1, H.size(0) - 1)
            cov = cov + 1e-6 * torch.eye(H.size(1), device=H.device)
            _, eigvecs = torch.linalg.eigh(cov)
            V_principal = eigvecs[:, -s_dim:]
            P_perp = torch.eye(H.size(1), device=H.device) - (V_principal @ V_principal.t())
            res_norms = torch.norm(H_c @ P_perp, p=2, dim=-1)
            r_mean = res_norms.mean()
            r_std = res_norms.std().clamp(min=1e-6)

            if name == "sup":
                self.mu_sup.copy_(mu)
                self.P_perp_sup.copy_(P_perp)
                self.res_mean_sup.copy_(r_mean)
                self.res_std_sup.copy_(r_std)
            else:
                self.mu_sub.copy_(mu)
                self.P_perp_sub.copy_(P_perp)
                self.res_mean_sub.copy_(r_mean)
                self.res_std_sub.copy_(r_std)

    def _branch_scores(self, logits, feats, branch):
        logits = logits.float()
        feats = feats.float()
        if branch == "sup":
            mu, P_perp = self.mu_sup, self.P_perp_sup
            r_mean, r_std = self.res_mean_sup, self.res_std_sup
            gamma = F.softplus(self.raw_gamma_sup)
            beta = F.softplus(self.raw_beta_sup)
            T = self.log_T_sup.exp().clamp(0.1, 10.0)
            b = self.b_sup
        else:
            mu, P_perp = self.mu_sub, self.P_perp_sub
            r_mean, r_std = self.res_mean_sub, self.res_std_sub
            gamma = F.softplus(self.raw_gamma_sub)
            beta = F.softplus(self.raw_beta_sub)
            T = self.log_T_sub.exp().clamp(0.1, 10.0)
            b = self.b_sub

        scaled_logits = logits / T
        if self.ood_mode == "msp":
            # MSP ablation: virtual novelty logit driven purely by -max_softmax_prob
            max_prob = F.softmax(scaled_logits, dim=-1).max(dim=-1, keepdim=True).values
            ood_signal = -beta * max_prob
        else:
            res = torch.norm((feats - mu) @ P_perp, p=2, dim=-1, keepdim=True)
            res_z = (res - r_mean) / r_std.clamp(min=1e-6)
            energy = -T * torch.logsumexp(scaled_logits, dim=-1, keepdim=True)
            if self.ood_mode == "energy":
                ood_signal = beta * energy
            elif self.ood_mode == "vim":
                ood_signal = gamma * res_z
            else:  # full (Energy + ViM)
                ood_signal = gamma * res_z + beta * energy

        l_novel = ood_signal + b
        aug_logits = torch.cat([scaled_logits, l_novel], dim=-1)
        return aug_logits, scaled_logits, ood_signal

    def coupled_probabilities(self, l_sup, l_sub, h_sup, h_sub):
        aug_l_sup, _, _ = self._branch_scores(l_sup, h_sup, "sup")
        aug_l_sub, _, _ = self._branch_scores(l_sub, h_sub, "sub")

        p_sup = F.softmax(aug_l_sup, dim=-1)
        p_sub = F.softmax(aug_l_sub, dim=-1)

        if self.use_coupling:
            q_nov = p_sup[:, -1:]
            p_sub_seen = (1.0 - q_nov) * p_sub[:, :-1]
            p_sub_novel = q_nov + (1.0 - q_nov) * p_sub[:, -1:]
            p_sub = torch.cat([p_sub_seen, p_sub_novel], dim=-1)

        return p_sup, p_sub

    @torch.no_grad()
    def compute_mean_seen_margins(self, model, loader, device):
        """Computes mean margin m = max(l/T) - ood_signal on seen validation samples."""
        model.eval()
        self.eval()
        use_amp = (device.type == "cuda")
        m_sup_list, m_sub_list = [], []
        for x, _, _, seen_sup, seen_sub in loader:
            x = x.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                l_sup, l_sub, h_sup, h_sub = model(x)
            _, sl_sup, ood_sup = self._branch_scores(l_sup, h_sup, "sup")
            _, sl_sub, ood_sub = self._branch_scores(l_sub, h_sub, "sub")

            seen_sup_mask = seen_sup.to(device)
            seen_sub_mask = seen_sub.to(device)
            if seen_sup_mask.any():
                m_sup = sl_sup[seen_sup_mask].max(dim=-1, keepdim=True).values - ood_sup[seen_sup_mask]
                m_sup_list.append(m_sup.cpu())
            if seen_sub_mask.any():
                m_sub = sl_sub[seen_sub_mask].max(dim=-1, keepdim=True).values - ood_sub[seen_sub_mask]
                m_sub_list.append(m_sub.cpu())

        mean_m_sup = torch.cat(m_sup_list).mean().item()
        mean_m_sub = torch.cat(m_sub_list).mean().item()
        return mean_m_sup, mean_m_sub

    @torch.no_grad()
    def transfer_and_align_from(self, src_calibrator, m_src_sup, m_src_sub, m_dst_sup, m_dst_sub):
        """Copies calibrated scalars from Phase A (63-class) and aligns bias to Phase B (87-class)."""
        self.raw_gamma_sup.copy_(src_calibrator.raw_gamma_sup.to(self.raw_gamma_sup.device))
        self.raw_beta_sup.copy_(src_calibrator.raw_beta_sup.to(self.raw_beta_sup.device))
        self.log_T_sup.copy_(src_calibrator.log_T_sup.to(self.log_T_sup.device))
        self.b_sup.copy_(src_calibrator.b_sup.to(self.b_sup.device) + (m_dst_sup - m_src_sup))

        self.raw_gamma_sub.copy_(src_calibrator.raw_gamma_sub.to(self.raw_gamma_sub.device))
        self.raw_beta_sub.copy_(src_calibrator.raw_beta_sub.to(self.raw_beta_sub.device))
        self.log_T_sub.copy_(src_calibrator.log_T_sub.to(self.log_T_sub.device))
        self.b_sub.copy_(src_calibrator.b_sub.to(self.b_sub.device) + (m_dst_sub - m_src_sub))


# =====================================================================
# 6. TRAINING, CALIBRATION, EVALUATION & INFERENCE HELPERS
# =====================================================================
def build_model(
    model_kind,
    backbone_sup,
    backbone_sub,
    K_sup,
    K_sub,
    use_adapters=True,
    grad_checkpointing=False,
    freeze_sup_backbone=False,
    pretrained=True,
):
    if model_kind == "v1":
        return HierarchicalOpenSetModelV1(
            backbone_sup, K_sup, K_sub, use_adapters=use_adapters, grad_checkpointing=grad_checkpointing, pretrained=pretrained
        )
    elif model_kind == "v2":
        return DecoupledDualEncoderModelV2(
            backbone_sup,
            backbone_sub,
            K_sup,
            K_sub,
            grad_checkpointing=grad_checkpointing,
            freeze_sup_backbone=freeze_sup_backbone,
            pretrained=pretrained,
        )
    raise ValueError(f"Unknown model_kind: {model_kind}")


def train_stage1(
    model,
    model_kind,
    train_loader,
    taxonomy_mask,
    K_sup,
    K_sub,
    epochs,
    lr,
    device,
    accum_steps=1,
    use_mixup=True,
    cutmix_prob=0.5,
    mixup_off_epochs=4,
    use_hier_loss=True,
    anchor_loader=None,
    tag="Stage 1",
):
    optimizer = torch.optim.AdamW(model.param_groups(lr), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_state = None
    best_anchor_acc = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        mixup_active = use_mixup and (epoch <= max(1, epochs - mixup_off_epochs))
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (x, y_sup, y_sub, _, _) in enumerate(tqdm(train_loader, desc=f"[{tag}] Ep {epoch:02d}/{epochs}", leave=False)):
            x, y_sup, y_sub = x.to(device), y_sup.to(device), y_sub.to(device)
            if mixup_active:
                if cutmix_prob > 0 and random.random() < cutmix_prob:
                    x_in, target_sup, target_sub = synchronized_hierarchical_cutmix(x, y_sup, y_sub, K_sup, K_sub)
                else:
                    x_in, target_sup, target_sub = synchronized_hierarchical_mixup(x, y_sup, y_sub, K_sup, K_sub)
            else:
                x_in = x
                target_sup = F.one_hot(y_sup, num_classes=K_sup).float()
                target_sub = F.one_hot(y_sub, num_classes=K_sub).float()

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                l_sup, l_sub, _, _ = model(x_in)
                loss_sup = soft_cross_entropy(l_sup, target_sup)
                loss_sub = soft_cross_entropy(l_sub, target_sub)
                loss = loss_sup + 1.5 * loss_sub
                if use_hier_loss:
                    loss_hier = hierarchical_consistency_loss(
                        l_sup, l_sub, taxonomy_mask, detach_sup=(model_kind == "v2")
                    )
                    loss = loss + 0.5 * loss_hier
                loss = loss / accum_steps

            scaler.scale(loss).backward()
            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item() * accum_steps

        scheduler.step()
        avg_loss = total_loss / max(1, len(train_loader))

        if anchor_loader is not None and epoch >= max(1, epochs - mixup_off_epochs):
            model.eval()
            correct_sub, total = 0, 0
            with torch.no_grad():
                for x, _, y_sub, _, _ in anchor_loader:
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        _, l_sub, _, _ = model(x.to(device))
                    correct_sub += (l_sub.argmax(dim=-1).cpu() == y_sub).sum().item()
                    total += y_sub.size(0)
            anchor_acc = 100.0 * correct_sub / max(1, total)
            print(f"[{tag}] Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Anchor 87-Sub Acc: {anchor_acc:.2f}%")
            if anchor_acc >= best_anchor_acc:
                best_anchor_acc = anchor_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"[{tag}] Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Mixup: {mixup_active}")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model


@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    use_amp = (device.type == "cuda")
    all_l_sup, all_l_sub, all_h_sup, all_h_sub = [], [], [], []
    all_y_sup, all_y_sub, all_seen_sup, all_seen_sub = [], [], [], []
    for x, y_sup, y_sub, seen_sup, seen_sub in loader:
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            l_sup, l_sub, h_sup, h_sub = model(x.to(device))
        all_l_sup.append(l_sup.float().cpu())
        all_l_sub.append(l_sub.float().cpu())
        all_h_sup.append(h_sup.float().cpu())
        all_h_sub.append(h_sub.float().cpu())
        all_y_sup.append(y_sup)
        all_y_sub.append(y_sub)
        all_seen_sup.append(seen_sup)
        all_seen_sub.append(seen_sub)
    return (
        torch.cat(all_l_sup),
        torch.cat(all_l_sub),
        torch.cat(all_h_sup),
        torch.cat(all_h_sub),
        torch.cat(all_y_sup),
        torch.cat(all_y_sub),
        torch.cat(all_seen_sup),
        torch.cat(all_seen_sub),
    )


def _cal_sample_weights(seen_mask, cal_balance, cal_seen_weight):
    w = torch.ones(seen_mask.size(0), dtype=torch.float32, device=seen_mask.device)
    if cal_balance:
        n_total = float(seen_mask.size(0))
        n_seen = float(seen_mask.sum().item())
        n_unseen = float((~seen_mask).sum().item())
        if n_seen > 0 and n_unseen > 0:
            w[seen_mask] = n_total / (2.0 * n_seen)
            w[~seen_mask] = n_total / (2.0 * n_unseen)
    if cal_seen_weight != 1.0:
        w[seen_mask] = w[seen_mask] * cal_seen_weight
    return w


def fit_calibrator(
    model,
    fit_eval_loader,
    cal_loader,
    device,
    ood_mode="full",
    use_coupling=True,
    cal_balance=False,
    cal_seen_weight=1.0,
    cal_seen_weight_sup=1.0,
    subspace_ratio_sup=0.6,
    subspace_ratio_sub=0.6,
):
    calibrator = VirtualNoveltyCalibrator(
        model.feat_dim_sup,
        model.feat_dim_sub,
        subspace_ratio_sup=subspace_ratio_sup,
        subspace_ratio_sub=subspace_ratio_sub,
        ood_mode=ood_mode,
        use_coupling=use_coupling,
    ).to(device)

    _, _, H_sup_fit, H_sub_fit, _, _, _, _ = extract_features(model, fit_eval_loader, device)
    calibrator.fit_pca_subspace(H_sup_fit.to(device), H_sub_fit.to(device))

    # Cache D_cal features once for fast, stable calibration
    l_sup_c, l_sub_c, h_sup_c, h_sub_c, y_sup_c, y_sub_c, seen_sup_c, seen_sub_c = extract_features(
        model, cal_loader, device
    )
    l_sup_c, l_sub_c = l_sup_c.to(device), l_sub_c.to(device)
    h_sup_c, h_sub_c = h_sup_c.to(device), h_sub_c.to(device)
    y_sup_c, y_sub_c = y_sup_c.to(device), y_sub_c.to(device)
    w_sup = _cal_sample_weights(seen_sup_c.to(device), cal_balance, cal_seen_weight_sup)
    w_sub = _cal_sample_weights(seen_sub_c.to(device), cal_balance, cal_seen_weight)

    cal_opt = torch.optim.Adam(calibrator.parameters(), lr=5e-2)
    calibrator.train()
    for _ in range(300):
        p_sup, p_sub = calibrator.coupled_probabilities(l_sup_c, l_sub_c, h_sup_c, h_sub_c)
        loss = (
            (w_sup * F.nll_loss(torch.log(p_sup.clamp(min=1e-8)), y_sup_c, reduction="none")).mean()
            + (w_sub * F.nll_loss(torch.log(p_sub.clamp(min=1e-8)), y_sub_c, reduction="none")).mean()
        )
        cal_opt.zero_grad()
        loss.backward()
        cal_opt.step()

    calibrator.eval()
    return calibrator


def calibrate_sup_via_rotations(
    model_v2,
    calibrator,
    records,
    eval_tf,
    img_size,
    batch_size,
    num_workers,
    seed,
    device,
    ood_mode="full",
    subspace_ratio_sup=0.25,
    cal_seen_weight_sup=1.0,
):
    """
    Calibrates the superclass branch of `calibrator` on REAL held-out animal superclasses
    across all 3 Leave-One-Superclass-Out rotations using cached backbone_sup features,
    avoiding synthetic jigsaw OOD distortion while leaving the subclass branch untouched.
    """
    model_v2.eval()
    use_amp = (device.type == "cuda")
    all_entries = [
        {
            "path": r["path"],
            "super_label": r["raw_super"],
            "sub_label": r["raw_sub"],
            "is_seen_super": True,
            "is_seen_sub": True,
            "is_synthetic_ood": False,
        }
        for r in records
    ]
    all_loader = DataLoader(
        HierarchicalDataset(all_entries, eval_tf, img_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    feats = []
    with torch.no_grad():
        for x, _, _, _, _ in all_loader:
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                z = model_v2.backbone_sup(x.to(device))
            feats.append(z.float().cpu())
    Z_all = torch.cat(feats, dim=0)
    path_to_idx = {r["path"]: i for i, r in enumerate(records)}
    feat_dim = Z_all.size(1)

    gammas, betas, log_ts, bs, ms = [], [], [], [], []
    for s_idx in [0, 1, 2]:
        fit_s, cal_s, val_s, _, K_sup_r, _ = create_open_set_splits(
            records, ood_paths=None, seed=seed, holdout_superclass=s_idx
        )
        fit_idx = [path_to_idx[x["path"]] for x in fit_s]
        cal_idx = [path_to_idx[x["path"]] for x in cal_s]
        val_idx = [path_to_idx[x["path"]] for x in val_s]

        Z_fit = Z_all[fit_idx].to(device)
        y_fit = torch.tensor([x["super_label"] for x in fit_s], dtype=torch.long, device=device)
        Z_cal = Z_all[cal_idx].to(device)
        y_cal = torch.tensor([x["super_label"] for x in cal_s], dtype=torch.long, device=device)
        seen_cal = torch.tensor([x["is_seen_super"] for x in cal_s], dtype=torch.bool, device=device)
        Z_val = Z_all[val_idx].to(device)
        seen_val = torch.tensor([x["is_seen_super"] for x in val_s], dtype=torch.bool, device=device)

        norm_r = nn.LayerNorm(feat_dim).to(device)
        head_r = nn.Linear(feat_dim, K_sup_r).to(device)
        opt_r = torch.optim.AdamW(list(norm_r.parameters()) + list(head_r.parameters()), lr=1e-2, weight_decay=1e-2)
        for _ in range(40):
            perm = torch.randperm(Z_fit.size(0), device=device)
            for start in range(0, Z_fit.size(0), 256):
                b = perm[start : start + 256]
                logits = head_r(norm_r(Z_fit[b]))
                y_oh = F.one_hot(y_fit[b], num_classes=K_sup_r).float()
                loss = soft_cross_entropy(logits, y_oh, label_smoothing=0.05)
                opt_r.zero_grad()
                loss.backward()
                opt_r.step()

        norm_r.eval()
        head_r.eval()
        with torch.no_grad():
            H_fit = norm_r(Z_fit)
            H_cal = norm_r(Z_cal)
            L_cal = head_r(H_cal)
            H_val = norm_r(Z_val)
            L_val = head_r(H_val)

        cal_r = VirtualNoveltyCalibrator(
            feat_dim,
            feat_dim,
            subspace_ratio_sup=subspace_ratio_sup,
            subspace_ratio_sub=subspace_ratio_sup,
            ood_mode=ood_mode,
            use_coupling=False,
        ).to(device)
        cal_r.fit_pca_subspace(H_fit, H_fit)
        w_sup_r = _cal_sample_weights(seen_cal, cal_balance=True, cal_seen_weight=cal_seen_weight_sup)
        opt_c = torch.optim.Adam([cal_r.raw_gamma_sup, cal_r.raw_beta_sup, cal_r.log_T_sup, cal_r.b_sup], lr=5e-2)
        cal_r.train()
        for _ in range(300):
            aug_l, _, _ = cal_r._branch_scores(L_cal, H_cal, "sup")
            p_sup = F.softmax(aug_l, dim=-1)
            loss_c = (w_sup_r * F.nll_loss(torch.log(p_sup.clamp(min=1e-8)), y_cal, reduction="none")).mean()
            opt_c.zero_grad()
            loss_c.backward()
            opt_c.step()

        cal_r.eval()
        with torch.no_grad():
            _, sl_val, ood_val = cal_r._branch_scores(L_val[seen_val], H_val[seen_val], "sup")
            m_rot = (sl_val.max(dim=-1, keepdim=True).values - ood_val).mean().item()
            gammas.append(cal_r.raw_gamma_sup.item())
            betas.append(cal_r.raw_beta_sup.item())
            log_ts.append(cal_r.log_T_sup.item())
            bs.append(cal_r.b_sup.item())
            ms.append(m_rot)

    with torch.no_grad():
        calibrator.raw_gamma_sup.fill_(float(np.mean(gammas)))
        calibrator.raw_beta_sup.fill_(float(np.mean(betas)))
        calibrator.log_T_sup.fill_(float(np.mean(log_ts)))
        mean_b_rot = float(np.mean(bs))
        mean_m_rot = float(np.mean(ms))

    return mean_b_rot, mean_m_rot


@torch.no_grad()
def evaluate_open_set(models_and_cals, loader, device, model_weights=None, model_weights_sup=None, model_weights_sub=None):
    """Evaluates single model or ensemble sequentially on GPU to stay VRAM-safe."""
    use_amp = (device.type == "cuda")
    def _norm_weights(w_in):
        if w_in is None:
            return [1.0 / len(models_and_cals)] * len(models_and_cals)
        w_sum = float(sum(w_in))
        return [float(w) / w_sum for w in w_in]

    weights_sup = _norm_weights(model_weights_sup if model_weights_sup is not None else model_weights)
    weights_sub = _norm_weights(model_weights_sub if model_weights_sub is not None else model_weights)

    all_y_sup, all_y_sub, all_seen_sup, all_seen_sub = [], [], [], []
    for _, y_sup, y_sub, seen_sup, seen_sub in loader:
        all_y_sup.append(y_sup)
        all_y_sub.append(y_sub)
        all_seen_sup.append(seen_sup)
        all_seen_sub.append(seen_sub)

    y_sup_all = torch.cat(all_y_sup)
    y_sub_all = torch.cat(all_y_sub)
    seen_sup_all = torch.cat(all_seen_sup)
    seen_sub_all = torch.cat(all_seen_sub)

    p_sup_sum, p_sub_sum = 0.0, 0.0
    for (m, c), ws, wb in zip(models_and_cals, weights_sup, weights_sub):
        m.to(device).eval()
        c.to(device).eval()
        m_ps, m_pb = [], []
        for x, _, _, _, _ in loader:
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                l_sup, l_sub, h_sup, h_sub = m(x.to(device))
            ps, pb = c.coupled_probabilities(l_sup, l_sub, h_sup, h_sub)
            m_ps.append(ps.cpu())
            m_pb.append(pb.cpu())
        p_sup_sum = p_sup_sum + ws * torch.cat(m_ps)
        p_sub_sum = p_sub_sum + wb * torch.cat(m_pb)
        m.cpu()
        c.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    p_sup = p_sup_sum
    p_sub = p_sub_sum

    sup_ce = F.nll_loss(torch.log(p_sup.clamp(min=1e-8)), y_sup_all).item()
    sub_ce = F.nll_loss(torch.log(p_sub.clamp(min=1e-8)), y_sub_all).item()

    pred_sup = p_sup.argmax(dim=-1)
    pred_sub = p_sub.argmax(dim=-1)

    sup_c_s = (pred_sup[seen_sup_all] == y_sup_all[seen_sup_all]).sum().item()
    sup_t_s = seen_sup_all.sum().item()
    sup_c_u = (pred_sup[~seen_sup_all] == y_sup_all[~seen_sup_all]).sum().item()
    sup_t_u = (~seen_sup_all).sum().item()

    sub_c_s = (pred_sub[seen_sub_all] == y_sub_all[seen_sub_all]).sum().item()
    sub_t_s = seen_sub_all.sum().item()
    sub_c_u = (pred_sub[~seen_sub_all] == y_sub_all[~seen_sub_all]).sum().item()
    sub_t_u = (~seen_sub_all).sum().item()

    return {
        "super_ce": sup_ce,
        "sub_ce": sub_ce,
        "super_acc_overall": 100.0 * (sup_c_s + sup_c_u) / max(1, sup_t_s + sup_t_u),
        "super_acc_seen": 100.0 * sup_c_s / max(1, sup_t_s),
        "super_acc_unseen": 100.0 * sup_c_u / max(1, sup_t_u),
        "sub_acc_overall": 100.0 * (sub_c_s + sub_c_u) / max(1, sub_t_s + sub_t_u),
        "sub_acc_seen": 100.0 * sub_c_s / max(1, sub_t_s),
        "sub_acc_unseen": 100.0 * sub_c_u / max(1, sub_t_u),
    }


def print_benchmark_table(metrics, title="Local Locked Open-Set Validation (D_val)"):
    print("\n" + "=" * 86)
    print(f" {title}")
    print("=" * 86)
    print(f"{'Metric':<34} | {'CLIP/B-32 Baseline':<20} | {'Your Model':<13} | {'Status'}")
    print("-" * 86)
    rows = [
        ("Super-class Cross-Entropy (↓)", "super_ce", True),
        ("Sub-class Cross-Entropy (↓)", "sub_ce", True),
        ("Super-class Acc Overall (%) (↑)", "super_acc_overall", False),
        ("Super-class Acc Seen (%) (↑)", "super_acc_seen", False),
        ("Super-class Acc Unseen (%) (↑)", "super_acc_unseen", False),
        ("Sub-class Acc Overall (%) (↑)", "sub_acc_overall", False),
        ("Sub-class Acc Seen (%) (↑)", "sub_acc_seen", False),
        ("Sub-class Acc Unseen (%) (↑)", "sub_acc_unseen", False),
    ]
    for label, key, lower_better in rows:
        b = BASELINE_METRICS[key]
        v = metrics[key]
        ok = (v < b) if lower_better else (v > b)
        print(f"{label:<34} | {b:<20.2f} | {v:<13.2f} | {'BEATS BASELINE' if ok else 'BELOW BASELINE'}")
    print("=" * 86 + "\n")


def _build_tta_views(x, use_tta, tta_4view=False):
    if not use_tta:
        return [x]
    views = [x, torch.flip(x, dims=[-1])]
    if tta_4view:
        _, _, h, w = x.shape
        ch, cw = max(1, int(round(h * 0.9))), max(1, int(round(w * 0.9)))
        top, left = (h - ch) // 2, (w - cw) // 2
        crop = F.interpolate(
            x[:, :, top : top + ch, left : left + cw],
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        )
        views.extend([crop, torch.flip(crop, dims=[-1])])
    return views


@torch.no_grad()
def predict_and_export_submission(
    prod_models_and_cals,
    test_loader,
    expected_num_test,
    template_df,
    template_img_col,
    out_dir,
    use_tta=True,
    tta_4view=False,
    model_weights=None,
    model_weights_sup=None,
    model_weights_sub=None,
    device=torch.device("cuda"),
):
    use_amp = (device.type == "cuda")
    def _norm_weights(w_in):
        if w_in is None:
            return [1.0 / len(prod_models_and_cals)] * len(prod_models_and_cals)
        w_sum = float(sum(w_in))
        return [float(w) / w_sum for w in w_in]

    weights_sup = _norm_weights(model_weights_sup if model_weights_sup is not None else model_weights)
    weights_sub = _norm_weights(model_weights_sub if model_weights_sub is not None else model_weights)

    fnames = []
    for _, batch_fnames in test_loader:
        fnames.extend(batch_fnames)

    P_sup_sum = np.zeros((len(fnames), OFFICIAL_NUM_SUPER_SEEN + 1), dtype=np.float64)
    P_sub_sum = np.zeros((len(fnames), OFFICIAL_NUM_SUB_SEEN + 1), dtype=np.float64)

    for idx_m, ((m, c), ws, wb) in enumerate(zip(prod_models_and_cals, weights_sup, weights_sub)):
        m.to(device).eval()
        c.to(device).eval()
        m_sup_list, m_sub_list = [], []
        for x, _ in tqdm(test_loader, desc=f"Predicting Test Set (Model {idx_m+1}/{len(prod_models_and_cals)})"):
            x = x.to(device)
            views = _build_tta_views(x, use_tta=use_tta, tta_4view=tta_4view)

            p_sup_acc, p_sub_acc = 0.0, 0.0
            for v in views:
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    l_sup, l_sub, h_sup, h_sub = m(v)
                ps, pb = c.coupled_probabilities(l_sup, l_sub, h_sup, h_sub)
                p_sup_acc = p_sup_acc + ps
                p_sub_acc = p_sub_acc + pb

            m_sup_list.append((p_sup_acc / len(views)).cpu().numpy())
            m_sub_list.append((p_sub_acc / len(views)).cpu().numpy())

        P_sup_sum += ws * np.concatenate(m_sup_list, axis=0)
        P_sub_sum += wb * np.concatenate(m_sub_list, axis=0)
        m.cpu()
        c.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    P_sup = P_sup_sum
    P_sub = P_sub_sum
    pred_sup = P_sup.argmax(axis=1)
    pred_sub = P_sub.argmax(axis=1)

    # STRICT SUBMISSION SANITY CHECKS
    assert len(fnames) == expected_num_test, f"Row mismatch: predicted {len(fnames)} vs {expected_num_test} test files!"
    assert P_sup.shape == (expected_num_test, OFFICIAL_NUM_SUPER_SEEN + 1), f"Unexpected P_sup shape: {P_sup.shape}"
    assert P_sub.shape == (expected_num_test, OFFICIAL_NUM_SUB_SEEN + 1), f"Unexpected P_sub shape: {P_sub.shape}"
    assert np.allclose(P_sup.sum(axis=1), 1.0, atol=1e-4), "Superclass probabilities do not sum to 1!"
    assert np.allclose(P_sub.sum(axis=1), 1.0, atol=1e-4), "Subclass probabilities do not sum to 1!"
    assert not np.isnan(P_sup).any() and not np.isnan(P_sub).any(), "NaN detected in predicted probabilities!"
    assert pred_sup.min() >= 0 and pred_sup.max() <= 3, f"Invalid superclass index range: {pred_sup.min()}..{pred_sup.max()}"
    assert pred_sub.min() >= 0 and pred_sub.max() <= 87, f"Invalid subclass index range: {pred_sub.min()}..{pred_sub.max()}"

    os.makedirs(out_dir, exist_ok=True)

    # 1) Hard-label submission (matches template_df columns if present)
    if template_df is not None and len(template_df.columns) == 3:
        sub_df = template_df.copy()
        sup_col = [col for col in sub_df.columns if col != template_img_col and "super" in col.lower()]
        sub_col = [col for col in sub_df.columns if col != template_img_col and "sub" in col.lower()]
        c_sup = sup_col[0] if sup_col else sub_df.columns[1]
        c_sub = sub_col[0] if sub_col else sub_df.columns[2]
        sub_df[template_img_col] = fnames
        sub_df[c_sup] = pred_sup
        sub_df[c_sub] = pred_sub
    else:
        sub_df = pd.DataFrame({
            "image": fnames,
            "superclass_index": pred_sup,
            "subclass_index": pred_sub,
        })

    pred_csv = os.path.join(out_dir, "submission_predictions.csv")
    sub_df.to_csv(pred_csv, index=False)

    # 2) Full probability submission (for Cross-Entropy evaluation portals)
    prob_cols = {template_img_col: fnames}
    for i in range(P_sup.shape[1]):
        prob_cols[f"superclass_prob_{i}"] = P_sup[:, i]
    for i in range(P_sub.shape[1]):
        prob_cols[f"subclass_prob_{i}"] = P_sub[:, i]
    prob_csv = os.path.join(out_dir, "submission_probabilities.csv")
    pd.DataFrame(prob_cols).to_csv(prob_csv, index=False)

    # Distribution diagnostics
    print("\n" + "=" * 70)
    print(f" EXPORTED FINAL SUBMISSION ({len(sub_df)} rows, ZERO missing files)")
    print("=" * 70)
    print(f"  Labels CSV : {pred_csv}")
    print(f"  Probs CSV  : {prob_csv}")
    print(f"  Superclass distribution (3=novel): {dict(zip(*np.unique(pred_sup, return_counts=True)))}")
    print(f"  Subclass novel (idx 87) count    : {(pred_sub == 87).sum()} / {len(pred_sub)} ({100.0*(pred_sub == 87).mean():.1f}%)")
    print(f"  Unique seen subclasses predicted : {len(set(pred_sub) - {87})} / {OFFICIAL_NUM_SUB_SEEN}")
    print("=" * 70 + "\n")


# =====================================================================
# 7. MAIN ENTRYPOINT
# =====================================================================
SUPERCLASS_NAMES = {0: "bird", 1: "dog", 2: "reptile"}


def run_phase_a_split(records, ood_paths, kinds, args, train_tf, eval_tf, device, holdout_superclass=None, out_prefix=""):
    fit_s, cal_s, val_s, tax_mask_a, K_sup_a, K_sub_a = create_open_set_splits(
        records, ood_paths, args.seed, holdout_superclass=holdout_superclass
    )
    tax_mask_a = tax_mask_a.to(device)
    rot_tag = f" [Holdout={SUPERCLASS_NAMES.get(holdout_superclass, holdout_superclass)}]" if holdout_superclass is not None else ""
    print(f"Phase A Splits{rot_tag} -> D_fit: {len(fit_s)} | D_cal: {len(cal_s)} | D_val: {len(val_s)} | Seen Supers: {K_sup_a} | Seen Subs: {K_sub_a}")

    eval_bs = min(args.batch_size * 2, 64)
    fit_loader = DataLoader(HierarchicalDataset(fit_s, train_tf, args.img_size), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    fit_eval_loader = DataLoader(HierarchicalDataset(fit_s, eval_tf, args.img_size), batch_size=eval_bs, shuffle=False, num_workers=args.num_workers)
    cal_loader = DataLoader(HierarchicalDataset(cal_s, eval_tf, args.img_size), batch_size=eval_bs, shuffle=False, num_workers=args.num_workers)
    val_loader = DataLoader(HierarchicalDataset(val_s, eval_tf, args.img_size), batch_size=eval_bs, shuffle=False, num_workers=args.num_workers)

    phase_a_pairs = {}
    phase_a_margins = {}
    per_kind_metrics = {}
    for kind in kinds:
        model_a = build_model(
            kind,
            args.backbone_sup,
            args.backbone_sub,
            K_sup_a,
            K_sub_a,
            use_adapters=(not args.disable_adapters),
            grad_checkpointing=args.grad_checkpointing,
            freeze_sup_backbone=args.freeze_sup_backbone,
        ).to(device)
        train_stage1(
            model_a, kind, fit_loader, tax_mask_a, K_sup_a, K_sub_a,
            epochs=args.epochs, lr=args.lr, device=device, accum_steps=args.accum_steps,
            use_mixup=(not args.disable_mixup), cutmix_prob=args.cutmix_prob,
            use_hier_loss=(not args.disable_hier_loss),
            tag=f"PhaseA-{kind.upper()}{rot_tag}",
        )
        cal_a = fit_calibrator(
            model_a, fit_eval_loader, cal_loader, device,
            ood_mode=args.ood_mode, use_coupling=(not args.disable_coupling),
            cal_balance=args.cal_balance,
            cal_seen_weight=args.cal_seen_weight,
            cal_seen_weight_sup=args.cal_seen_weight_sup,
            subspace_ratio_sup=args.subspace_ratio_sup,
            subspace_ratio_sub=args.subspace_ratio_sub,
        )
        if args.sup_rotation_cal and holdout_superclass is None and kind == "v2":
            mean_b_rot, mean_m_rot = calibrate_sup_via_rotations(
                model_a,
                cal_a,
                records,
                eval_tf,
                args.img_size,
                eval_bs,
                args.num_workers,
                args.seed,
                device,
                ood_mode=args.ood_mode,
                subspace_ratio_sup=args.subspace_ratio_sup,
                cal_seen_weight_sup=args.cal_seen_weight_sup,
            )
            m_phase_a_sup, _ = cal_a.compute_mean_seen_margins(model_a, val_loader, device)
            with torch.no_grad():
                cal_a.b_sup.copy_(torch.tensor(mean_b_rot + (m_phase_a_sup - mean_m_rot), device=device))
            print(
                f"[PhaseA-V2] Real-Rotation Superclass Calibration -> "
                f"b_rot={mean_b_rot:.3f}, m_rot={mean_m_rot:.3f}, m_A={m_phase_a_sup:.3f} -> b_sup={cal_a.b_sup.item():.3f}"
            )
        with torch.no_grad():
            cal_a.b_sup.add_(args.sup_novel_bias_offset)
            cal_a.b_sub.add_(args.sub_novel_bias_offset)
        phase_a_margins[kind] = cal_a.compute_mean_seen_margins(model_a, val_loader, device)
        metrics_k = evaluate_open_set([(model_a, cal_a)], val_loader, device)
        print_benchmark_table(metrics_k, title=f"Phase A Locked D_val Benchmark ({kind.upper()}){rot_tag}")
        with open(os.path.join(args.out_dir, f"{out_prefix}val_metrics_{kind}.json"), "w") as f:
            json.dump(metrics_k, f, indent=2)
        per_kind_metrics[kind] = metrics_k
        model_a.cpu()
        cal_a.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        phase_a_pairs[kind] = (model_a, cal_a)

    if len(kinds) > 1:
        w2_sup = args.v2_weight if args.v2_weight_sup is None else args.v2_weight_sup
        w2_sub = args.v2_weight if args.v2_weight_sub is None else args.v2_weight_sub
        ens_metrics = evaluate_open_set(
            [phase_a_pairs[k] for k in kinds],
            val_loader,
            device,
            model_weights_sup=[1.0 - w2_sup, w2_sup],
            model_weights_sub=[1.0 - w2_sub, w2_sub],
        )
        print_benchmark_table(ens_metrics, title=f"Phase A Locked D_val Benchmark (V1 + V2 ENSEMBLE){rot_tag}")
        final_val_metrics = ens_metrics
    else:
        final_val_metrics = per_kind_metrics[kinds[0]]

    with open(os.path.join(args.out_dir, f"{out_prefix}val_metrics.json"), "w") as f:
        json.dump(final_val_metrics, f, indent=2)

    return phase_a_pairs, phase_a_margins, final_val_metrics, per_kind_metrics


def main():
    parser = argparse.ArgumentParser(description="COMS 4776 Final Submission & Benchmark Pipeline")
    parser.add_argument("--data_dir", type=str, required=True, help="Root folder containing train_data.csv, train_images/, test_images/")
    parser.add_argument("--test_dir", type=str, default=None, help="Optional override path to test images folder")
    parser.add_argument("--ood_dir", type=str, default=None, help="Optional folder of external OOD images for stronger novel-superclass calibration")
    parser.add_argument("--out_dir", type=str, default="./outputs", help="Output directory for checkpoints, metrics, and submission CSVs")

    parser.add_argument("--model_type", type=str, default="v1", choices=["v1", "v2", "ensemble"])
    parser.add_argument("--backbone_sup", type=str, default="convnext_tiny.fb_in22k")
    parser.add_argument("--backbone_sub", type=str, default="convnext_small.fb_in22k")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--accum_steps", type=int, default=1, help="Gradient accumulation steps for VRAM-constrained GPUs")
    parser.add_argument("--grad_checkpointing", action="store_true", help="Enable activation checkpointing to save VRAM")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0 if os.name == "nt" else 2)

    # Ablation & inference flags
    parser.add_argument("--disable_adapters", action="store_true", help="Ablation: linear probing without V1 Residual Adapters")
    parser.add_argument("--disable_mixup", action="store_true", help="Ablation: disable synchronized hierarchical Mixup & CutMix")
    parser.add_argument("--cutmix_prob", type=float, default=0.5, help="Probability of using CutMix vs Mixup when mixing is active")
    parser.add_argument("--disable_hier_loss", action="store_true", help="Ablation: disable KL hierarchical consistency loss")
    parser.add_argument("--disable_coupling", action="store_true", help="Ablation: disable Eq. (3) hierarchical novelty coupling")
    parser.add_argument("--ood_mode", type=str, default="full", choices=["full", "energy", "vim", "msp"])
    parser.add_argument("--holdout_superclass", type=int, default=None, choices=[0, 1, 2], help="Hold out one real superclass (0=bird, 1=dog, 2=reptile) as novel")
    parser.add_argument("--superclass_rotations", action="store_true", help="Run all 3 leave-one-superclass-out rotations (bird, dog, reptile) for Phase A evaluation")
    parser.add_argument("--tta", action="store_true", help="Enable horizontal-flip Test-Time Augmentation at inference")
    parser.add_argument("--tta_4view", action="store_true", help="Extend --tta to 4 views (orig, flip, 90%% center crop, flipped crop)")
    parser.add_argument("--cal_balance", action="store_true", help="Balance seen vs novel loss weights in Stage 2 D_cal calibration")
    parser.add_argument("--cal_seen_weight", type=float, default=1.0, help="Additional weight multiplier on seen SUBCLASS samples during Stage 2 calibration")
    parser.add_argument("--cal_seen_weight_sup", type=float, default=1.0, help="Additional weight multiplier on seen SUPERCLASS samples during Stage 2 calibration")
    parser.add_argument("--subspace_ratio_sup", type=float, default=0.6, help="PCA subspace fraction for superclass ViM residual")
    parser.add_argument("--subspace_ratio_sub", type=float, default=0.6, help="PCA subspace fraction for subclass ViM residual")
    parser.add_argument("--freeze_sup_backbone", action="store_true", help="Freeze Model V2 superclass backbone to preserve open-set OOD separation")
    parser.add_argument("--sup_rotation_cal", action="store_true", help="Calibrate Model V2 superclass novelty on real Leave-One-Superclass-Out rotations")
    parser.add_argument("--sup_novel_bias_offset", type=float, default=0.0, help="Manual bias offset added to calibrated superclass novel logit")
    parser.add_argument("--sub_novel_bias_offset", type=float, default=0.0, help="Manual bias offset added to calibrated subclass novel logit (negative boosts seen recall)")
    parser.add_argument("--v2_weight", type=float, default=0.5, help="Default ensemble weight for Model V2 (Model V1 gets 1 - v2_weight)")
    parser.add_argument("--v2_weight_sup", type=float, default=None, help="Optional separate V2 ensemble weight for superclass probabilities")
    parser.add_argument("--v2_weight_sub", type=float, default=None, help="Optional separate V2 ensemble weight for subclass probabilities")
    parser.add_argument("--split_anchor_margin", action="store_true", help="Use separate Phase B anchor halves for checkpointing vs margin-shift alignment")
    parser.add_argument("--infer_from_dir", type=str, default=None, help="Skip training and run Phase C test inference from saved prod_*_87sub.pt checkpoints in this folder")
    parser.add_argument("--eval_only", action="store_true", help="Run Phase A local open-set benchmark only (skip Phase B full retrain & test export)")
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device} | Mode: {args.model_type} | OOD: {args.ood_mode} | ImgSize: {args.img_size} | BS: {args.batch_size}x{args.accum_steps} | CutMixProb: {args.cutmix_prob}")

    train_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=7),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    kinds = ["v1", "v2"] if args.model_type == "ensemble" else [args.model_type]

    if args.infer_from_dir:
        eval_bs = min(args.batch_size * 2, 64)
        prod_pairs = []
        for kind in kinds:
            ckpt_path = os.path.join(args.infer_from_dir, f"prod_{kind}_87sub.pt")
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location="cpu")
            model_b = build_model(
                kind,
                args.backbone_sup,
                args.backbone_sub,
                OFFICIAL_NUM_SUPER_SEEN,
                OFFICIAL_NUM_SUB_SEEN,
                use_adapters=(not args.disable_adapters),
                freeze_sup_backbone=args.freeze_sup_backbone,
                pretrained=False,
            )
            model_b.load_state_dict(ckpt["model"])
            cal_b = VirtualNoveltyCalibrator(
                model_b.feat_dim_sup,
                model_b.feat_dim_sub,
                subspace_ratio_sup=args.subspace_ratio_sup,
                subspace_ratio_sub=args.subspace_ratio_sub,
                ood_mode=args.ood_mode,
                use_coupling=(not args.disable_coupling),
            )
            cal_b.load_state_dict(ckpt["calibrator"])
            with torch.no_grad():
                cal_b.b_sup.add_(args.sup_novel_bias_offset)
                cal_b.b_sub.add_(args.sub_novel_bias_offset)
            print(
                f"[InferOnly-{kind.upper()}] Loaded {ckpt_path} | "
                f"b_sup={cal_b.b_sup.item():.3f} | b_sub={cal_b.b_sub.item():.3f}"
            )
            prod_pairs.append((model_b, cal_b))

        test_items, template_df, template_img_col = load_test_items(args.data_dir, args.test_dir)
        test_loader = DataLoader(
            TestImageDataset(test_items, eval_tf),
            batch_size=eval_bs,
            shuffle=False,
            drop_last=False,
            num_workers=args.num_workers,
        )
        w2_sup = args.v2_weight if args.v2_weight_sup is None else args.v2_weight_sup
        w2_sub = args.v2_weight if args.v2_weight_sub is None else args.v2_weight_sub
        prod_weights_sup = [1.0 - w2_sup, w2_sup] if len(prod_pairs) > 1 else None
        prod_weights_sub = [1.0 - w2_sub, w2_sub] if len(prod_pairs) > 1 else None
        predict_and_export_submission(
            prod_pairs,
            test_loader,
            expected_num_test=len(test_items),
            template_df=template_df,
            template_img_col=template_img_col,
            out_dir=args.out_dir,
            use_tta=args.tta,
            tta_4view=args.tta_4view,
            model_weights_sup=prod_weights_sup,
            model_weights_sub=prod_weights_sub,
            device=device,
        )
        return

    records = load_train_records(args.data_dir)
    ood_paths = load_external_ood_paths(args.ood_dir)

    if args.superclass_rotations:
        rot_summary = {"per_rotation": {}, "mean": {}}
        for s_idx in [0, 1, 2]:
            s_name = SUPERCLASS_NAMES[s_idx]
            pairs_r, _, final_r, per_kind_r = run_phase_a_split(
                records, ood_paths, kinds, args, train_tf, eval_tf, device,
                holdout_superclass=s_idx, out_prefix=f"rotation_{s_name}_",
            )
            rot_summary["per_rotation"][s_name] = {"final": final_r, "per_kind": per_kind_r}
            del pairs_r
            if device.type == "cuda":
                torch.cuda.empty_cache()

        metric_keys = list(next(iter(rot_summary["per_rotation"].values()))["final"].keys())
        rot_summary["mean"]["final"] = {
            k: float(np.mean([rot_summary["per_rotation"][s]["final"][k] for s in ["bird", "dog", "reptile"]]))
            for k in metric_keys
        }
        rot_summary["mean"]["per_kind"] = {
            kind: {
                k: float(np.mean([rot_summary["per_rotation"][s]["per_kind"][kind][k] for s in ["bird", "dog", "reptile"]]))
                for k in metric_keys
            }
            for kind in kinds
        }
        with open(os.path.join(args.out_dir, "rotations_summary.json"), "w") as f:
            json.dump(rot_summary, f, indent=2)
        print_benchmark_table(rot_summary["mean"]["final"], title="Mean Across All 3 Held-Out Superclass Rotations (bird, dog, reptile)")
        return

    # =================================================================
    # PHASE A: LEAKAGE-FREE OPEN-SET BENCHMARK & CALIBRATION LEARNING
    # =================================================================
    phase_a_pairs, phase_a_margins, _, _ = run_phase_a_split(
        records, ood_paths, kinds, args, train_tf, eval_tf, device,
        holdout_superclass=args.holdout_superclass,
    )

    if args.eval_only or args.holdout_superclass is not None:
        print("--eval_only / --holdout_superclass set; skipping Phase B full 87-subclass retrain and test submission export.")
        return

    eval_bs = min(args.batch_size * 2, 64)
    # Free Phase A backbones completely (keep only lightweight calibrators)
    phase_a_cals = {k: pair[1] for k, pair in phase_a_pairs.items()}
    del phase_a_pairs
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =================================================================
    # PHASE B: FULL 87-SUBCLASS RETRAIN & CALIBRATION TRANSFER (0..86 + 87)
    # =================================================================
    anchor_frac = 0.06 if args.split_anchor_margin else 0.05
    full_train_s, anchor_s, tax_mask_b, K_sup_b, K_sub_b = create_full_production_split(
        records, anchor_frac=anchor_frac, seed=args.seed
    )
    if args.split_anchor_margin and len(anchor_s) >= 2:
        anchor_ckpt_s = anchor_s[0::2]
        anchor_margin_s = anchor_s[1::2]
    else:
        anchor_ckpt_s = anchor_s
        anchor_margin_s = anchor_s
    tax_mask_b = tax_mask_b.to(device)
    print(
        f"Phase B Full Splits -> Train: {len(full_train_s)} | AnchorCkpt: {len(anchor_ckpt_s)} "
        f"| AnchorMargin: {len(anchor_margin_s)} | Super: 0..{K_sup_b-1} | Sub: 0..{K_sub_b-1}"
    )

    full_train_loader = DataLoader(HierarchicalDataset(full_train_s, train_tf, args.img_size), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    full_eval_loader = DataLoader(HierarchicalDataset(full_train_s, eval_tf, args.img_size), batch_size=eval_bs, shuffle=False, num_workers=args.num_workers)
    anchor_loader = DataLoader(HierarchicalDataset(anchor_ckpt_s, eval_tf, args.img_size), batch_size=eval_bs, shuffle=False, num_workers=args.num_workers)
    margin_loader = DataLoader(HierarchicalDataset(anchor_margin_s, eval_tf, args.img_size), batch_size=eval_bs, shuffle=False, num_workers=args.num_workers)

    prod_pairs = []
    for kind in kinds:
        model_b = build_model(
            kind,
            args.backbone_sup,
            args.backbone_sub,
            K_sup_b,
            K_sub_b,
            use_adapters=(not args.disable_adapters),
            grad_checkpointing=args.grad_checkpointing,
            freeze_sup_backbone=args.freeze_sup_backbone,
        ).to(device)
        train_stage1(
            model_b, kind, full_train_loader, tax_mask_b, K_sup_b, K_sub_b,
            epochs=args.epochs, lr=args.lr, device=device, accum_steps=args.accum_steps,
            use_mixup=(not args.disable_mixup), cutmix_prob=args.cutmix_prob,
            use_hier_loss=(not args.disable_hier_loss),
            anchor_loader=anchor_loader, tag=f"PhaseB-Full87-{kind.upper()}",
        )

        # Build 87-class calibrator, fit PCA on all 87 subclasses, and align biases via seen-margin shift
        cal_b = VirtualNoveltyCalibrator(
            model_b.feat_dim_sup,
            model_b.feat_dim_sub,
            subspace_ratio_sup=args.subspace_ratio_sup,
            subspace_ratio_sub=args.subspace_ratio_sub,
            ood_mode=args.ood_mode,
            use_coupling=(not args.disable_coupling),
        ).to(device)
        _, _, H_sup_full, H_sub_full, _, _, _, _ = extract_features(model_b, full_eval_loader, device)
        cal_b.fit_pca_subspace(H_sup_full.to(device), H_sub_full.to(device))

        cal_a = phase_a_cals[kind]
        with torch.no_grad():
            cal_b.raw_gamma_sup.copy_(cal_a.raw_gamma_sup.to(device))
            cal_b.raw_beta_sup.copy_(cal_a.raw_beta_sup.to(device))
            cal_b.log_T_sup.copy_(cal_a.log_T_sup.to(device))
            cal_b.raw_gamma_sub.copy_(cal_a.raw_gamma_sub.to(device))
            cal_b.raw_beta_sub.copy_(cal_a.raw_beta_sub.to(device))
            cal_b.log_T_sub.copy_(cal_a.log_T_sub.to(device))

        m_src_sup, m_src_sub = phase_a_margins[kind]
        m_dst_sup, m_dst_sub = cal_b.compute_mean_seen_margins(model_b, margin_loader, device)
        cal_b.transfer_and_align_from(cal_a, m_src_sup, m_src_sub, m_dst_sup, m_dst_sub)

        print(
            f"[PhaseB-{kind.upper()}] Margin Shift Alignment -> "
            f"Super b: {cal_a.b_sup.item():.3f} -> {cal_b.b_sup.item():.3f} | "
            f"Sub b: {cal_a.b_sub.item():.3f} -> {cal_b.b_sub.item():.3f}"
        )

        ckpt_path = os.path.join(args.out_dir, f"prod_{kind}_87sub.pt")
        torch.save({"model": model_b.state_dict(), "calibrator": cal_b.state_dict()}, ckpt_path)
        model_b.cpu()
        cal_b.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        prod_pairs.append((model_b, cal_b))

    # =================================================================
    # PHASE C: TEST INFERENCE & STRICTLY VERIFIED SUBMISSION EXPORT
    # =================================================================
    test_items, template_df, template_img_col = load_test_items(args.data_dir, args.test_dir)
    test_loader = DataLoader(
        TestImageDataset(test_items, eval_tf),
        batch_size=eval_bs,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
    )
    w2_sup = args.v2_weight if args.v2_weight_sup is None else args.v2_weight_sup
    w2_sub = args.v2_weight if args.v2_weight_sub is None else args.v2_weight_sub
    prod_weights_sup = [1.0 - w2_sup, w2_sup] if len(prod_pairs) > 1 else None
    prod_weights_sub = [1.0 - w2_sub, w2_sub] if len(prod_pairs) > 1 else None
    predict_and_export_submission(
        prod_pairs,
        test_loader,
        expected_num_test=len(test_items),
        template_df=template_df,
        template_img_col=template_img_col,
        out_dir=args.out_dir,
        use_tta=args.tta,
        tta_4view=args.tta_4view,
        model_weights_sup=prod_weights_sup,
        model_weights_sub=prod_weights_sub,
        device=device,
    )


if __name__ == "__main__":
    main()
