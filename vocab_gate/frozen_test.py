"""Frozen-backbone control: identical splits, calibrator and metrics as the sweep.
Only difference is that the pretrained encoders never receive gradients."""
import os, importlib.util, sys, json, argparse, torch, torch.nn as nn, torch.nn.functional as F, timm
from torch.utils.data import DataLoader
from torchvision import transforms

_PIPELINE = os.environ.get("FSP_PATH", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "final_submission_pipeline.py"))
spec = importlib.util.spec_from_file_location("fsp", _PIPELINE)
m = importlib.util.module_from_spec(spec); sys.modules["fsp"] = m; spec.loader.exec_module(m)


class FrozenDualEncoder(nn.Module):
    """Mirrors DecoupledDualEncoderModelV2 but with both backbones frozen in eval mode."""
    def __init__(self, bb_sup, bb_sub, num_super, num_sub):
        super().__init__()
        self.backbone_sup = timm.create_model(bb_sup, pretrained=True, num_classes=0)
        self.backbone_sub = timm.create_model(bb_sub, pretrained=True, num_classes=0)
        for p in self.backbone_sup.parameters(): p.requires_grad_(False)
        for p in self.backbone_sub.parameters(): p.requires_grad_(False)
        self.feat_dim_sup = self.backbone_sup.num_features
        self.feat_dim_sub = self.backbone_sub.num_features
        self.norm_sup = nn.LayerNorm(self.feat_dim_sup)
        self.head_sup = nn.Linear(self.feat_dim_sup, num_super)
        self.neck_sub = nn.Sequential(
            nn.Linear(self.feat_dim_sub, self.feat_dim_sub), nn.GELU(), nn.LayerNorm(self.feat_dim_sub)
        )
        self.sub_weight = nn.Parameter(torch.randn(num_sub, self.feat_dim_sub))
        nn.init.xavier_uniform_(self.sub_weight)
        self.logit_scale = nn.Parameter(torch.tensor(16.0))

    def train(self, mode=True):
        super().train(mode)
        self.backbone_sup.eval(); self.backbone_sub.eval()   # keep frozen encoders deterministic
        return self

    def forward(self, x):
        with torch.no_grad():
            z_sup = self.backbone_sup(x)
            z_sub = self.backbone_sub(x)
        h_sup = self.norm_sup(z_sup.detach())
        l_sup = self.head_sup(h_sup)
        z_sub = z_sub.detach()
        h_sub = z_sub + 0.25 * self.neck_sub(z_sub)
        l_sub = self.logit_scale.clamp(1.0, 50.0) * F.linear(
            F.normalize(h_sub, p=2, dim=-1), F.normalize(self.sub_weight, p=2, dim=-1))
        return l_sup, l_sub, h_sup, h_sub

    def param_groups(self, lr):
        head = (list(self.norm_sup.parameters()) + list(self.head_sup.parameters())
                + list(self.neck_sub.parameters()) + [self.sub_weight, self.logit_scale])
        return [{"params": head, "lr": lr}]


ap = argparse.ArgumentParser()
ap.add_argument("--bb_sup", default="vit_base_patch16_siglip_224.webli")
ap.add_argument("--bb_sub", default="convnextv2_base.fcmae_ft_in22k_in1k")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--batch_size", type=int, default=32)
ap.add_argument("--tag", default="frozen")
a = ap.parse_args()

dev = torch.device("cuda")
m.seed_everything(42)
train_tf = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(), transforms.RandAugment(num_ops=2, magnitude=7),
    transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
eval_tf = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

recs = m.load_train_records("./data")
fit_s, cal_s, val_s, tax, K_sup, K_sub = m.create_open_set_splits(recs, None, 42, None)
tax = tax.to(dev)
print(f"D_fit {len(fit_s)} | D_cal {len(cal_s)} | D_val {len(val_s)} | K_sup {K_sup} K_sub {K_sub}")

eb = 64
fit_loader  = DataLoader(m.HierarchicalDataset(fit_s, train_tf, 224), batch_size=a.batch_size, shuffle=True,  num_workers=8)
fit_eval    = DataLoader(m.HierarchicalDataset(fit_s, eval_tf, 224),  batch_size=eb, shuffle=False, num_workers=8)
cal_loader  = DataLoader(m.HierarchicalDataset(cal_s, eval_tf, 224),  batch_size=eb, shuffle=False, num_workers=8)
val_loader  = DataLoader(m.HierarchicalDataset(val_s, eval_tf, 224),  batch_size=eb, shuffle=False, num_workers=8)

model = FrozenDualEncoder(a.bb_sup, a.bb_sub, K_sup, K_sub).to(dev)
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_all = sum(p.numel() for p in model.parameters())
print(f"trainable params {n_tr/1e6:.2f}M / {n_all/1e6:.1f}M total ({100*n_tr/n_all:.2f}%)")

m.train_stage1(model, "v2", fit_loader, tax, K_sup, K_sub, epochs=a.epochs, lr=a.lr, device=dev,
               accum_steps=1, use_mixup=True, cutmix_prob=0.5, use_hier_loss=True, tag=a.tag)
cal = m.fit_calibrator(model, fit_eval, cal_loader, dev, ood_mode="full", use_coupling=True)
met = m.evaluate_open_set([(model, cal)], val_loader, dev)
m.print_benchmark_table(met, title=f"FROZEN BACKBONES ({a.bb_sup} + {a.bb_sub})")
json.dump(met, open(f"frozen_{a.tag}.json", "w"), indent=2)
