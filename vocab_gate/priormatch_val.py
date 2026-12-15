"""Oracle validation of prior matching on D_val, where the true novel rates are known by construction.

Trains one Phase A model, then compares locked-D_val metrics with the calibrator's own
fitted bias vs. a bias solved to reproduce D_val's true novel fractions.
"""
import os, importlib.util, sys, json, argparse, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

_PIPELINE = os.environ.get("FSP_PATH", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "final_submission_pipeline.py"))
spec = importlib.util.spec_from_file_location("fsp", _PIPELINE)
m = importlib.util.module_from_spec(spec); sys.modules["fsp"] = m; spec.loader.exec_module(m)

ap = argparse.ArgumentParser()
ap.add_argument("--bb_sup", default="vit_base_patch16_siglip_224.webli")
ap.add_argument("--bb_sub", default="convnextv2_base.fcmae_ft_in22k_in1k")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--batch_size", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--tag", default="pm")
a = ap.parse_args()

dev = torch.device("cuda")
m.seed_everything(42)
train_tf = transforms.Compose([
    transforms.Resize((224,224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(), transforms.RandAugment(num_ops=2, magnitude=7),
    transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
eval_tf = transforms.Compose([
    transforms.Resize((224,224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

recs = m.load_train_records("./data")
fit_s, cal_s, val_s, tax, K_sup, K_sub = m.create_open_set_splits(recs, None, 42, None)
tax = tax.to(dev)

# D_val's true composition -- known because we built the split
true_sup_nov = sum(1 for v in val_s if not v["is_seen_super"]) / len(val_s)
true_sub_nov = sum(1 for v in val_s if not v["is_seen_sub"]) / len(val_s)
print(f"D_val n={len(val_s)} | TRUE novel-super {true_sup_nov*100:.2f}% | TRUE novel-sub {true_sub_nov*100:.2f}%")

eb = 64
fit_loader = DataLoader(m.HierarchicalDataset(fit_s, train_tf, 224), batch_size=a.batch_size, shuffle=True, num_workers=8)
fit_eval   = DataLoader(m.HierarchicalDataset(fit_s, eval_tf, 224), batch_size=eb, shuffle=False, num_workers=8)
cal_loader = DataLoader(m.HierarchicalDataset(cal_s, eval_tf, 224), batch_size=eb, shuffle=False, num_workers=8)
val_loader = DataLoader(m.HierarchicalDataset(val_s, eval_tf, 224), batch_size=eb, shuffle=False, num_workers=8)

model = m.build_model("v2", a.bb_sup, a.bb_sub, K_sup, K_sub).to(dev)
m.train_stage1(model, "v2", fit_loader, tax, K_sup, K_sub, epochs=a.epochs, lr=a.lr, device=dev,
               accum_steps=1, use_mixup=True, cutmix_prob=0.5, use_hier_loss=True, tag=a.tag)
cal = m.fit_calibrator(model, fit_eval, cal_loader, dev, ood_mode="full", use_coupling=True)
torch.save({"model": model.state_dict(), "calibrator": cal.state_dict()}, f"phaseA_{a.tag}.pt")

base = m.evaluate_open_set([(model, cal)], val_loader, dev)
m.print_benchmark_table(base, title="BEFORE prior matching (calibrator's own D_cal-fitted bias)")

# Cache D_val scores, then solve the bias that reproduces D_val's true novel rates
y_sup = torch.cat([b[1] for b in val_loader]); y_sub = torch.cat([b[2] for b in val_loader])
seen_sup = torch.cat([b[3] for b in val_loader]); seen_sub = torch.cat([b[4] for b in val_loader])

class _Wrap:                       # cache_test_scores expects (x, name) batches
    def __init__(self, dl): self.dl = dl
    def __iter__(self):
        for x, *_ in self.dl: yield x, [""] * x.size(0)
    def __len__(self): return len(self.dl)

cache, _ = m.cache_test_scores([(model, cal)], _Wrap(val_loader), dev, use_tta=False, tta_4view=False)
o_sup, o_sub = m.match_test_priors(cache, [1.0], true_sup_nov, true_sub_nov)
P_sup, P_sub = m.probs_from_cache(cache, [1.0], o_sup, o_sub)

def metrics(P_sup, P_sub):
    ps, pb = P_sup.argmax(-1), P_sub.argmax(-1)
    return {
        "super_ce": F.nll_loss(torch.log(P_sup.clamp(min=1e-8)), y_sup).item(),
        "sub_ce": F.nll_loss(torch.log(P_sub.clamp(min=1e-8)), y_sub).item(),
        "super_acc_overall": 100.0*(ps == y_sup).float().mean().item(),
        "super_acc_seen": 100.0*(ps[seen_sup] == y_sup[seen_sup]).float().mean().item(),
        "super_acc_unseen": 100.0*(ps[~seen_sup] == y_sup[~seen_sup]).float().mean().item(),
        "sub_acc_overall": 100.0*(pb == y_sub).float().mean().item(),
        "sub_acc_seen": 100.0*(pb[seen_sub] == y_sub[seen_sub]).float().mean().item(),
        "sub_acc_unseen": 100.0*(pb[~seen_sub] == y_sub[~seen_sub]).float().mean().item(),
    }

after = metrics(P_sup, P_sub)
m.print_benchmark_table(after, title="AFTER prior matching to D_val's TRUE novel rates")
json.dump({"before": base, "after": after, "offset_sup": o_sup, "offset_sub": o_sub,
           "true_sup_nov": true_sup_nov, "true_sub_nov": true_sub_nov},
          open(f"priormatch_{a.tag}.json", "w"), indent=2)
print("\nDELTA (negative CE = better):")
for k in base:
    d = after[k] - base[k]
    print(f"  {k:22s} {base[k]:8.4f} -> {after[k]:8.4f}  ({d:+.4f})")
