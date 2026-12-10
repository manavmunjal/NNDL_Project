import os
import glob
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
# 1. REPRODUCIBILITY & OFFICIAL BASELINE METRICS
# =====================================================================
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

# =====================================================================
# 2. DATASET & LEAKAGE-FREE OPEN-SET SPLIT BUILDER
# =====================================================================
class HierarchicalDataset(Dataset):
    def __init__(self, samples, transform=None, simulate_novel_super_prob=0.0, img_size=128):
        """
        samples: list of dicts with keys:
          'path', 'super_label', 'sub_label', 'is_seen_super', 'is_seen_sub',
          'novel_super_idx', 'novel_sub_idx'
        """
        self.samples = samples
        self.transform = transform
        self.simulate_novel_super_prob = simulate_novel_super_prob
        self.ood_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomInvert(p=1.0),
            transforms.RandomSolarize(threshold=128.0, p=1.0),
            transforms.GaussianBlur(kernel_size=9, sigma=(2.0, 4.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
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

        # Optional synthetic OOD sample for calibrating/testing novel superclass
        if self.simulate_novel_super_prob > 0 and random.random() < self.simulate_novel_super_prob:
            x = self.ood_transform(img)
            c, h, w = x.shape
            patches = x.unfold(1, h // 2, h // 2).unfold(2, w // 2, w // 2)
            patches = patches.contiguous().view(c, 4, h // 2, w // 2)
            perm = torch.randperm(4)
            patches = patches[:, perm, :, :]
            x = patches.view(c, h, w)
            super_y = item["novel_super_idx"]
            sub_y = item["novel_sub_idx"]
            seen_super = False
            seen_sub = False
        else:
            x = self.transform(img) if self.transform else transforms.ToTensor()(img)

        return (
            x,
            torch.tensor(super_y, dtype=torch.long),
            torch.tensor(sub_y, dtype=torch.long),
            seen_super,
            seen_sub,
        )


class TestImageDataset(Dataset):
    def __init__(self, img_dir, image_names, transform=None):
        self.img_dir = img_dir
        self.image_names = image_names
        self.transform = transform

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        name = self.image_names[idx]
        path = os.path.join(self.img_dir, name)
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        return img, name


def load_raw_records(data_dir):
    """
    Supports either:
      1) CSV format: data_dir/train_data.csv + data_dir/train_images/
      2) Folder format: data_dir/train/<superclass>/<subclass>/<img.ext>
    """
    csv_path = os.path.join(data_dir, "train_data.csv")
    if not os.path.exists(csv_path):
        if os.path.exists(os.path.join("data", "train_data.csv")):
            csv_path = os.path.join("data", "train_data.csv")
        elif os.path.exists("train_data.csv"):
            csv_path = "train_data.csv"

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        img_folder = os.path.join(data_dir, "train_images")
        if not os.path.exists(img_folder):
            if os.path.exists(os.path.join("data", "train_images")):
                img_folder = os.path.join("data", "train_images")
            elif os.path.exists("train_images"):
                img_folder = "train_images"
        records = []
        for _, row in df.iterrows():
            img_name = str(row["image"])
            path = os.path.join(img_folder, img_name) if not os.path.exists(img_name) else img_name
            records.append({
                "path": path,
                "raw_super": int(row["superclass_index"]),
                "raw_sub": int(row["subclass_index"]),
            })
        return records

    # Folder-based parsing: data_dir/train/<superclass>/<subclass>/*
    train_root = os.path.join(data_dir, "train")
    if not os.path.exists(train_root):
        train_root = data_dir

    super_names = sorted([
        d for d in os.listdir(train_root)
        if os.path.isdir(os.path.join(train_root, d))
    ])
    super_to_idx = {name: i for i, name in enumerate(super_names)}

    records = []
    sub_names_set = set()
    temp_items = []
    for s_name in super_names:
        s_dir = os.path.join(train_root, s_name)
        sub_dirs = sorted([
            d for d in os.listdir(s_dir)
            if os.path.isdir(os.path.join(s_dir, d))
        ])
        for sub_name in sub_dirs:
            full_sub_name = f"{s_name}/{sub_name}"
            sub_names_set.add(full_sub_name)
            sub_dir = os.path.join(s_dir, sub_name)
            for img_file in glob.glob(os.path.join(sub_dir, "*.*")):
                if img_file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                    temp_items.append((img_file, super_to_idx[s_name], full_sub_name))

    sub_list = sorted(list(sub_names_set))
    sub_to_idx = {name: i for i, name in enumerate(sub_list)}
    for path, s_idx, sub_name in temp_items:
        records.append({
            "path": path,
            "raw_super": s_idx,
            "raw_sub": sub_to_idx[sub_name],
        })
    return records


def create_open_set_splits(records, seed=42):
    """
    Creates leakage-free splits:
      - D_fit: Seen classes only (remapped to contiguous indices 0 .. K_sub_seen - 1)
      - D_cal: Held-out seen images + Cal-only unseen subclasses (mapped to K_sub_seen = 'novel')
      - D_val: Held-out seen images + Val-only unseen subclasses (disjoint from D_cal)
    """
    rng = random.Random(seed)
    super_to_subs = {}
    for r in records:
        super_to_subs.setdefault(r["raw_super"], set()).add(r["raw_sub"])

    seen_subs, cal_novel_subs, val_novel_subs = set(), set(), set()
    for s_idx, subs in super_to_subs.items():
        subs = sorted(list(subs))
        rng.shuffle(subs)
        n = len(subs)
        n_cal = max(1, int(0.12 * n))
        n_val = max(1, int(0.12 * n))
        cal_novel_subs.update(subs[:n_cal])
        val_novel_subs.update(subs[n_cal:n_cal + n_val])
        seen_subs.update(subs[n_cal + n_val:])

    seen_sub_list = sorted(list(seen_subs))
    sub_remap = {old_idx: new_idx for new_idx, old_idx in enumerate(seen_sub_list)}
    K_super_seen = len(super_to_subs)  # 3 (bird, dog, reptile)
    K_sub_seen = len(seen_sub_list)
    novel_super_idx = K_super_seen     # index 3 = 'novel'
    novel_sub_idx = K_sub_seen         # index K_sub_seen = 'novel'

    # Build taxonomy mask M in {0, 1}^{K_super_seen x K_sub_seen}
    taxonomy_mask = torch.zeros(K_super_seen, K_sub_seen)
    for r in records:
        if r["raw_sub"] in sub_remap:
            taxonomy_mask[r["raw_super"], sub_remap[r["raw_sub"]]] = 1.0

    # Partition seen-subclass records across D_fit (80%), D_cal (10%), D_val (10%)
    sub_to_records = {}
    for r in records:
        sub_to_records.setdefault(r["raw_sub"], []).append(r)

    fit_samples, cal_samples, val_samples = [], [], []
    for raw_sub, items in sub_to_records.items():
        rng.shuffle(items)
        if raw_sub in seen_subs:
            n = len(items)
            n_fit = int(0.80 * n)
            n_cal = int(0.10 * n)
            for idx, item in enumerate(items):
                entry = {
                    "path": item["path"],
                    "super_label": item["raw_super"],
                    "sub_label": sub_remap[raw_sub],
                    "is_seen_super": True,
                    "is_seen_sub": True,
                    "novel_super_idx": novel_super_idx,
                    "novel_sub_idx": novel_sub_idx,
                }
                if idx < n_fit:
                    fit_samples.append(entry)
                elif idx < n_fit + n_cal:
                    cal_samples.append(entry)
                else:
                    val_samples.append(entry)
        elif raw_sub in cal_novel_subs:
            for item in items:
                cal_samples.append({
                    "path": item["path"],
                    "super_label": item["raw_super"],
                    "sub_label": novel_sub_idx,
                    "is_seen_super": True,
                    "is_seen_sub": False,
                    "novel_super_idx": novel_super_idx,
                    "novel_sub_idx": novel_sub_idx,
                })
        elif raw_sub in val_novel_subs:
            for item in items:
                val_samples.append({
                    "path": item["path"],
                    "super_label": item["raw_super"],
                    "sub_label": novel_sub_idx,
                    "is_seen_super": True,
                    "is_seen_sub": False,
                    "novel_super_idx": novel_super_idx,
                    "novel_sub_idx": novel_sub_idx,
                })

    return fit_samples, cal_samples, val_samples, taxonomy_mask, K_super_seen, K_sub_seen


# =====================================================================
# 3. MODEL V1: HIERARCHICAL RESIDUAL ADAPTERS + COSINE SUB-HEAD
# =====================================================================
class ResidualAdapter(nn.Module):
    def __init__(self, in_dim, out_dim, bottleneck_dim=128, alpha=0.2, skip_dim=None):
        super().__init__()
        self.alpha = alpha
        skip_dim = skip_dim if skip_dim is not None else in_dim
        self.proj_skip = nn.Identity() if skip_dim == out_dim else nn.Linear(skip_dim, out_dim, bias=False)
        self.down = nn.Linear(in_dim, bottleneck_dim)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(bottleneck_dim)
        self.up = nn.Linear(bottleneck_dim, out_dim)

    def forward(self, x, base_skip):
        return (1.0 - self.alpha) * self.proj_skip(base_skip) + self.alpha * self.up(self.norm(self.act(self.down(x))))


class HierarchicalOpenSetModel(nn.Module):
    def __init__(self, backbone_name, num_super, num_sub, alpha=0.25, use_adapters=True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
        feat_dim = self.backbone.num_features
        self.use_adapters = use_adapters

        # Hierarchical Residual Adapters (Eq. 1 in Proposal)
        self.adapter_sup = ResidualAdapter(feat_dim, feat_dim, bottleneck_dim=128, alpha=alpha, skip_dim=feat_dim)
        self.adapter_sub = ResidualAdapter(feat_dim * 2, feat_dim, bottleneck_dim=256, alpha=alpha, skip_dim=feat_dim)

        # Coarse linear head & Fine-grained cosine-similarity head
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


# =====================================================================
# 4. SYNCHRONIZED HIERARCHICAL MIXUP & CONSISTENCY LOSS
# =====================================================================
def synchronized_hierarchical_mixup(x, y_sup, y_sub, num_super, num_sub, alpha=0.4):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1.0 - lam) * x[index, :]
    y_sup_oh = F.one_hot(y_sup, num_classes=num_super).float()
    y_sub_oh = F.one_hot(y_sub, num_classes=num_sub).float()

    # Identical lambda preserves coarse-to-fine probability marginalization
    mixed_y_sup = lam * y_sup_oh + (1.0 - lam) * y_sup_oh[index]
    mixed_y_sub = lam * y_sub_oh + (1.0 - lam) * y_sub_oh[index]
    return mixed_x, mixed_y_sup, mixed_y_sub


def soft_cross_entropy(logits, soft_targets, label_smoothing=0.05):
    num_classes = logits.size(-1)
    smoothed = (1.0 - label_smoothing) * soft_targets + label_smoothing / num_classes
    log_probs = F.log_softmax(logits, dim=-1)
    return -(smoothed * log_probs).sum(dim=-1).mean()


def hierarchical_consistency_loss(l_sup, l_sub, taxonomy_mask):
    """
    KL divergence between marginalized subclass probabilities and superclass probabilities.
    """
    p_sub = F.softmax(l_sub, dim=-1)                        # (B, K_sub)
    p_sup_from_sub = torch.matmul(p_sub, taxonomy_mask.t())  # (B, K_sup)
    p_sup_from_sub = p_sup_from_sub.clamp(min=1e-7)
    log_p_sup = F.log_softmax(l_sup, dim=-1)
    return F.kl_div(log_p_sup, p_sup_from_sub, reduction="batchmean")


# =====================================================================
# 5. STAGE 2: ENERGY + ViM VIRTUAL NOVELTY LOGIT CALIBRATOR
# =====================================================================
class VirtualNoveltyCalibrator(nn.Module):
    """
    Implements Eq. (2) & Eq. (3) from the Proposal:
      E_t(x; T_t) = -T_t * log sum_k exp(l_{t,k} / T_t)
      l_novel^{(t)} = gamma_t * ||P_t^perp (h_t - mu_t)||_2 + beta_t * E_t(x; T_t) + b_t
    """
    def __init__(self, feat_dim, subspace_ratio=0.6, use_vim=True, use_coupling=True):
        super().__init__()
        self.subspace_dim = int(feat_dim * subspace_ratio)
        self.use_vim = use_vim
        self.use_coupling = use_coupling

        self.register_buffer("mu_sup", torch.zeros(1, feat_dim))
        self.register_buffer("P_perp_sup", torch.eye(feat_dim))
        self.register_buffer("mu_sub", torch.zeros(1, feat_dim))
        self.register_buffer("P_perp_sub", torch.eye(feat_dim))

        # Learnable calibration parameters (gamma, beta, log_T, b)
        self.gamma_sup = nn.Parameter(torch.tensor(1.0))
        self.beta_sup = nn.Parameter(torch.tensor(1.0))
        self.log_T_sup = nn.Parameter(torch.tensor(0.0))
        self.b_sup = nn.Parameter(torch.tensor(-2.0))

        self.gamma_sub = nn.Parameter(torch.tensor(1.0))
        self.beta_sub = nn.Parameter(torch.tensor(1.0))
        self.log_T_sub = nn.Parameter(torch.tensor(0.0))
        self.b_sub = nn.Parameter(torch.tensor(-1.0))

    @torch.no_grad()
    def fit_pca_subspace(self, H_sup, H_sub):
        """Computes mean and orthogonal complement projection matrix P_t^perp from D_fit features."""
        for name, H in [("sup", H_sup), ("sub", H_sub)]:
            mu = H.mean(dim=0, keepdim=True)
            H_centered = H - mu
            cov = (H_centered.t() @ H_centered) / max(1, (H.size(0) - 1))
            eigvals, eigvecs = torch.linalg.eigh(cov)
            V_principal = eigvecs[:, -self.subspace_dim:]
            P_perp = torch.eye(H.size(1), device=H.device) - (V_principal @ V_principal.t())
            if name == "sup":
                self.mu_sup.copy_(mu)
                self.P_perp_sup.copy_(P_perp)
            else:
                self.mu_sub.copy_(mu)
                self.P_perp_sub.copy_(P_perp)

    def compute_augmented_logits(self, l_sup, l_sub, h_sup, h_sub):
        # Superclass virtual novelty logit
        T_sup = self.log_T_sup.exp().clamp(0.1, 10.0)
        energy_sup = -T_sup * torch.logsumexp(l_sup / T_sup, dim=-1, keepdim=True)
        res_sup = torch.norm((h_sup - self.mu_sup) @ self.P_perp_sup, p=2, dim=-1, keepdim=True) if self.use_vim else 0.0
        l_novel_sup = self.gamma_sup * res_sup + self.beta_sup * energy_sup + self.b_sup
        aug_l_sup = torch.cat([l_sup / T_sup, l_novel_sup], dim=-1)

        # Subclass virtual novelty logit
        T_sub = self.log_T_sub.exp().clamp(0.1, 10.0)
        energy_sub = -T_sub * torch.logsumexp(l_sub / T_sub, dim=-1, keepdim=True)
        res_sub = torch.norm((h_sub - self.mu_sub) @ self.P_perp_sub, p=2, dim=-1, keepdim=True) if self.use_vim else 0.0
        l_novel_sub = self.gamma_sub * res_sub + self.beta_sub * energy_sub + self.b_sub
        aug_l_sub = torch.cat([l_sub / T_sub, l_novel_sub], dim=-1)

        return aug_l_sup, aug_l_sub

    def coupled_probabilities(self, l_sup, l_sub, h_sup, h_sub):
        """
        Applies Normalized Hierarchical Novelty Coupling (Eq. 3 in Proposal)
        so that all (K_sub + 1) probabilities strictly sum to 1.
        """
        aug_l_sup, aug_l_sub = self.compute_augmented_logits(l_sup, l_sub, h_sup, h_sub)
        p_sup = F.softmax(aug_l_sup, dim=-1)
        p_sub = F.softmax(aug_l_sub, dim=-1)

        if not self.use_coupling:
            return p_sup, p_sub

        p_sup_novel = p_sup[:, -1:]                     # (B, 1)
        p_sub_seen = p_sub[:, :-1]                      # (B, K_sub)
        p_sub_novel = p_sub[:, -1:]                     # (B, 1)

        tilde_p_sub_seen = (1.0 - p_sup_novel) * p_sub_seen
        tilde_p_sub_novel = p_sup_novel + (1.0 - p_sup_novel) * p_sub_novel
        tilde_p_sub = torch.cat([tilde_p_sub_seen, tilde_p_sub_novel], dim=-1)

        return p_sup, tilde_p_sub


# =====================================================================
# 6. EVALUATION & BENCHMARK TABLE PRINTER
# =====================================================================
@torch.no_grad()
def evaluate_open_set(model, calibrator, loader, device, amp=False):
    model.eval()
    calibrator.eval()

    sup_ces, sub_ces = [], []
    sup_correct_seen, sup_total_seen = 0, 0
    sup_correct_unseen, sup_total_unseen = 0, 0
    sub_correct_seen, sub_total_seen = 0, 0
    sub_correct_unseen, sub_total_unseen = 0, 0

    for x, y_sup, y_sub, seen_sup, seen_sub in loader:
        x, y_sup, y_sub = x.to(device), y_sup.to(device), y_sub.to(device)
        seen_sup, seen_sub = seen_sup.to(device), seen_sub.to(device)

        with torch.amp.autocast('cuda', enabled=(amp and device.type == 'cuda')):
            l_sup, l_sub, h_sup, h_sub = model(x)
            p_sup, p_sub = calibrator.coupled_probabilities(l_sup, l_sub, h_sup, h_sub)

        # Categorical Cross-Entropy over (K_t + 1) classes
        log_p_sup = torch.log(p_sup.clamp(min=1e-8))
        log_p_sub = torch.log(p_sub.clamp(min=1e-8))
        sup_ces.append(F.nll_loss(log_p_sup, y_sup, reduction="none").cpu())
        sub_ces.append(F.nll_loss(log_p_sub, y_sub, reduction="none").cpu())

        pred_sup = p_sup.argmax(dim=-1)
        pred_sub = p_sub.argmax(dim=-1)

        # Superclass Seen / Unseen Accuracy
        if seen_sup.any():
            sup_correct_seen += (pred_sup[seen_sup] == y_sup[seen_sup]).sum().item()
            sup_total_seen += seen_sup.sum().item()
        if (~seen_sup).any():
            sup_correct_unseen += (pred_sup[~seen_sup] == y_sup[~seen_sup]).sum().item()
            sup_total_unseen += (~seen_sup).sum().item()

        # Subclass Seen / Unseen Accuracy
        if seen_sub.any():
            sub_correct_seen += (pred_sub[seen_sub] == y_sub[seen_sub]).sum().item()
            sub_total_seen += seen_sub.sum().item()
        if (~seen_sub).any():
            sub_correct_unseen += (pred_sub[~seen_sub] == y_sub[~seen_sub]).sum().item()
            sub_total_unseen += (~seen_sub).sum().item()

    sup_ce = torch.cat(sup_ces).mean().item()
    sub_ce = torch.cat(sub_ces).mean().item()

    sup_acc_overall = 100.0 * (sup_correct_seen + sup_correct_unseen) / max(1, sup_total_seen + sup_total_unseen)
    sup_acc_seen = 100.0 * sup_correct_seen / max(1, sup_total_seen)
    sup_acc_unseen = 100.0 * sup_correct_unseen / max(1, sup_total_unseen)

    sub_acc_overall = 100.0 * (sub_correct_seen + sub_correct_unseen) / max(1, sub_total_seen + sub_total_unseen)
    sub_acc_seen = 100.0 * sub_correct_seen / max(1, sub_total_seen)
    sub_acc_unseen = 100.0 * sub_correct_unseen / max(1, sub_total_unseen)

    return {
        "super_ce": sup_ce,
        "sub_ce": sub_ce,
        "super_acc_overall": sup_acc_overall,
        "super_acc_seen": sup_acc_seen,
        "super_acc_unseen": sup_acc_unseen,
        "sub_acc_overall": sub_acc_overall,
        "sub_acc_seen": sub_acc_seen,
        "sub_acc_unseen": sub_acc_unseen,
    }


def print_benchmark_comparison(metrics):
    print("\n" + "=" * 86)
    print(f"{'Metric':<36} | {'CLIP/B-32 Baseline':<18} | {'Your Model':<12} | {'Status'}")
    print("-" * 86)
    rows = [
        ("Super-class Cross-Entropy (lower)", "super_ce", True),
        ("Sub-class Cross-Entropy (lower)", "sub_ce", True),
        ("Super-class Acc Overall (%) (higher)", "super_acc_overall", False),
        ("Super-class Acc Seen (%) (higher)", "super_acc_seen", False),
        ("Super-class Acc Unseen (%) (higher)", "super_acc_unseen", False),
        ("Sub-class Acc Overall (%) (higher)", "sub_acc_overall", False),
        ("Sub-class Acc Seen (%) (higher)", "sub_acc_seen", False),
        ("Sub-class Acc Unseen (%) (higher)", "sub_acc_unseen", False),
    ]
    for label, key, lower_is_better in rows:
        base_val = BASELINE_METRICS[key]
        our_val = metrics[key]
        beaten = (our_val < base_val) if lower_is_better else (our_val > base_val)
        status = "BEATS BASELINE" if beaten else "BELOW BASELINE"
        print(f"{label:<36} | {base_val:<18.2f} | {our_val:<12.2f} | {status}")
    print("=" * 86 + "\n")


# =====================================================================
# 7. MAIN TRAINING & CALIBRATION PIPELINE
# =====================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to dataset root")
    parser.add_argument("--backbone", type=str, default="convnext_tiny.fb_in22k")
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--accum_steps", type=int, default=1, help="Gradient accumulation steps to simulate larger batch size")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--mixup_alpha", type=float, default=0.4)
    parser.add_argument("--num_workers", type=int, default=0, help="Dataloader workers (default 0 for reliable Windows execution)")
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision training")
    parser.add_argument("--save_checkpoint", type=str, default="best_model.pt", help="Path to save model checkpoint")
    parser.add_argument("--no_adapters", action="store_true", help="Ablation: disable residual adapters")
    parser.add_argument("--no_vim", action="store_true", help="Ablation: use energy only without PCA residual")
    parser.add_argument("--no_coupling", action="store_true", help="Ablation: disable Eq. 3 hierarchical coupling")
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    use_amp = (not args.no_amp) and (device.type == "cuda")
    print(f"Using device: {device} (AMP: {use_amp})")

    # 1. Load data and build leakage-free open-set splits
    records = load_raw_records(args.data_dir)
    fit_s, cal_s, val_s, tax_mask, K_sup, K_sub = create_open_set_splits(records)
    tax_mask = tax_mask.to(device)
    print(f"Splits -> D_fit: {len(fit_s)} | D_cal: {len(cal_s)} | D_val: {len(val_s)} | Seen Subclasses: {K_sub}")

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

    fit_loader = DataLoader(
        HierarchicalDataset(fit_s, train_tf, simulate_novel_super_prob=0.0, img_size=args.img_size),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    fit_eval_loader = DataLoader(
        HierarchicalDataset(fit_s, eval_tf, simulate_novel_super_prob=0.0, img_size=args.img_size),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    cal_loader = DataLoader(
        HierarchicalDataset(cal_s, eval_tf, simulate_novel_super_prob=0.12, img_size=args.img_size),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        HierarchicalDataset(val_s, eval_tf, simulate_novel_super_prob=0.12, img_size=args.img_size),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    # 2. Stage 1: Train Backbone + Hierarchical Residual Adapters on D_fit
    model = HierarchicalOpenSetModel(
        args.backbone, K_sup, K_sub, use_adapters=not args.no_adapters
    ).to(device)

    # Optimizer parameters
    param_groups = [
        {"params": model.backbone.parameters(), "lr": args.lr * 0.1},
        {"params": model.head_sup.parameters(), "lr": args.lr},
        {"params": [model.sub_weight, model.logit_scale], "lr": args.lr},
    ]
    if not args.no_adapters:
        param_groups.extend([
            {"params": model.adapter_sup.parameters(), "lr": args.lr},
            {"params": model.adapter_sub.parameters(), "lr": args.lr},
        ])

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    print("\n--- Stage 1: Training Hierarchical Residual Adapters on D_fit ---")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        # Disable Mixup in the last 3 epochs so feature clusters sharpen for PCA/ViM
        current_mixup = args.mixup_alpha if epoch <= (args.epochs - 3) else 0.0
        optimizer.zero_grad()
        for step, (x, y_sup, y_sub, _, _) in enumerate(tqdm(fit_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)):
            x, y_sup, y_sub = x.to(device), y_sup.to(device), y_sub.to(device)
            mixed_x, mixed_y_sup, mixed_y_sub = synchronized_hierarchical_mixup(
                x, y_sup, y_sub, K_sup, K_sub, alpha=current_mixup
            )

            with torch.amp.autocast('cuda', enabled=use_amp):
                l_sup, l_sub, _, _ = model(mixed_x)
                loss_sup = soft_cross_entropy(l_sup, mixed_y_sup)
                loss_sub = soft_cross_entropy(l_sub, mixed_y_sub)
                loss_hier = hierarchical_consistency_loss(l_sup, l_sub, tax_mask)
                loss = (loss_sup + 1.5 * loss_sub + 0.5 * loss_hier) / args.accum_steps

            scaler.scale(loss).backward()
            if (step + 1) % args.accum_steps == 0 or (step + 1) == len(fit_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            total_loss += loss.item() * args.accum_steps
        scheduler.step()
        print(f"Epoch {epoch:02d} | Train Loss: {total_loss / len(fit_loader):.4f}")

    # 3. Stage 2: Extract PCA Subspace on D_fit & Calibrate Virtual Novelty Logit on D_cal
    print("\n--- Stage 2: Extracting Subspace & Calibrating Virtual Novelty Logits on D_cal ---")
    model.eval()
    feat_dim = model.backbone.num_features
    calibrator = VirtualNoveltyCalibrator(
        feat_dim, use_vim=not args.no_vim, use_coupling=not args.no_coupling
    ).to(device)

    all_h_sup, all_h_sub = [], []
    with torch.no_grad():
        for x, _, _, _, _ in fit_eval_loader:
            with torch.amp.autocast('cuda', enabled=use_amp):
                _, _, h_sup, h_sub = model(x.to(device))
            all_h_sup.append(h_sup.float())
            all_h_sub.append(h_sub.float())
    calibrator.fit_pca_subspace(torch.cat(all_h_sup, dim=0), torch.cat(all_h_sub, dim=0))

    cal_opt = torch.optim.Adam(calibrator.parameters(), lr=5e-2)
    for cal_epoch in range(1, 26):
        calibrator.train()
        for x, y_sup, y_sub, _, _ in cal_loader:
            x, y_sup, y_sub = x.to(device), y_sup.to(device), y_sub.to(device)
            with torch.no_grad():
                with torch.amp.autocast('cuda', enabled=use_amp):
                    l_sup, l_sub, h_sup, h_sub = model(x)
                l_sup, l_sub, h_sup, h_sub = l_sup.float(), l_sub.float(), h_sup.float(), h_sub.float()
            p_sup, p_sub = calibrator.coupled_probabilities(l_sup, l_sub, h_sup, h_sub)
            loss_cal = (
                F.nll_loss(torch.log(p_sup.clamp(min=1e-8)), y_sup) +
                F.nll_loss(torch.log(p_sub.clamp(min=1e-8)), y_sub)
            )
            cal_opt.zero_grad()
            loss_cal.backward()
            cal_opt.step()

    # 4. Stage 3: Evaluate on Locked D_val Against Baseline
    print("\n--- Stage 3: Evaluating on Locked Open-Set Validation Split (D_val) ---")
    val_metrics = evaluate_open_set(model, calibrator, val_loader, device, amp=use_amp)
    print_benchmark_comparison(val_metrics)

    # Save checkpoint
    if args.save_checkpoint:
        torch.save({
            "model_state": model.state_dict(),
            "calibrator_state": calibrator.state_dict(),
            "val_metrics": val_metrics,
            "args": vars(args)
        }, args.save_checkpoint)
        print(f"Saved model and calibrator checkpoint to {args.save_checkpoint}")

if __name__ == "__main__":
    main()