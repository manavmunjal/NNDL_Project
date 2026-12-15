"""Subclass head on frozen ViT-H features, evaluated open-set on the pipeline's own splits.

Measures the question that matters: among images whose SUPERCLASS is seen (bird/dog/reptile),
can we tell a seen subclass from a novel species? Synthetic-OOD rows are excluded because the
real system routes novel superclasses via the vocabulary gate, not this head.
"""
import importlib.util, sys, json, torch, numpy as np, pandas as pd, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

_PIPELINE = os.environ.get("FSP_PATH", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "final_submission_pipeline.py"))
spec = importlib.util.spec_from_file_location("fsp", _PIPELINE)
m = importlib.util.module_from_spec(spec); sys.modules["fsp"] = m; spec.loader.exec_module(m)

Z = torch.load("feat_vith_train.pt", weights_only=False).float()
df = pd.read_csv("./data/train_data.csv")
path_to_row = {n: i for i, n in enumerate(df["image"])}
V = torch.load("vocab_gate_train.pt", weights_only=False)["logits"].float()
maps = json.load(open("vocab_maps.json"))
sub_to_in1k = {int(k): int(v) for k, v in maps["sub_to_in1k"].items()}

recs = m.load_train_records("./data")
fit_s, cal_s, val_s, tax, K_sup, K_sub = m.create_open_set_splits(recs, None, 42, None)
import os
def rows(split): return torch.tensor([path_to_row[os.path.basename(s["path"])] for s in split])

fit_r = rows(fit_s); val_r = rows(val_s)
y_fit = torch.tensor([s["sub_label"] for s in fit_s])
# evaluate only where the superclass is SEEN (the gate handles novel superclasses)
keep = torch.tensor([s["is_seen_super"] and not s.get("is_synthetic_ood", False) for s in val_s])
val_r, val_s2 = val_r[keep], [s for s, k in zip(val_s, keep.tolist()) if k]
y_val = torch.tensor([s["sub_label"] for s in val_s2])
seen_val = torch.tensor([s["is_seen_sub"] for s in val_s2])
print(f"D_fit {len(fit_r)} (63 seen subclasses) | D_val seen-superclass subset {len(val_r)}"
      f" -> seen-sub {int(seen_val.sum())}, novel-sub {int((~seen_val).sum())}")
true_nov = (~seen_val).float().mean().item()

Xf, Xv = Z[fit_r].numpy(), Z[val_r].numpy()
clf = LogisticRegression(max_iter=3000, C=10.0)
clf.fit(Xf, y_fit.numpy())
P = torch.tensor(clf.predict_proba(Xv), dtype=torch.float32)
pred_seen = torch.tensor(clf.classes_)[P.argmax(-1)]
closed = (pred_seen[seen_val] == y_val[seen_val]).float().mean().item() * 100
print(f"\nclosed-set accuracy on seen subclasses (ViT-H probe): {closed:.2f}%")

# novelty signals
msp = P.max(-1).values
seen_in1k = sorted({sub_to_in1k[int(c)] for c in clf.classes_ if int(c) in sub_to_in1k})
Vv = V[val_r]
voc_seen = Vv[:, seen_in1k].max(-1).values           # best match among seen species names
voc_all = Vv.max(-1).values                           # best match in the whole 1k vocabulary
voc_margin = voc_seen - voc_all                       # 0 when top-1 is a seen species, else negative

def evaluate(score, name):
    """Threshold so the predicted novel rate equals the true novel rate, then report accuracy."""
    thr = torch.quantile(score, torch.tensor(true_nov))
    is_nov = score <= thr
    pred = torch.where(is_nov, torch.full_like(y_val, K_sub), pred_seen)
    a_seen = (pred[seen_val] == y_val[seen_val]).float().mean().item() * 100
    a_nov = (pred[~seen_val] == K_sub).float().mean().item() * 100
    overall = (pred == y_val).float().mean().item() * 100
    print(f"  {name:28s} seen {a_seen:6.2f}%  novel {a_nov:6.2f}%  overall {overall:6.2f}%")
    return overall

print(f"\nnovelty scores thresholded to the true novel rate ({100*true_nov:.1f}%):")
evaluate(msp, "probe MSP")
evaluate(voc_margin, "vocabulary margin")
for w in [0.25, 0.5, 1.0, 2.0]:
    evaluate(msp + w * voc_margin * 10, f"MSP + {w}x vocab margin")
print("\nreference (your leaderboard entry): sub seen 76.86%  novel 97.52%")
