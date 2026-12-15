"""Where does the gate's superclass decision still go wrong?

No labels exist for the test set, so this does two things:
  1. finds the gate's actual mistakes on the labelled TRAINING images
  2. measures how close test images sit to the seen/novel boundary
"""
import torch, pandas as pd, json, numpy as np, collections
from timm.data import ImageNetInfo

info = ImageNetInfo()
lem = [info.index_to_description(i, detailed=True).split(":")[0] for i in range(1000)]
maps = json.load(open("vocab_maps.json"))
GROUP = {int(k): int(v) for k, v in maps["group"].items()}
NAMES = {0: "bird", 1: "dog", 2: "reptile", 3: "novel"}

# ---------- 1. real mistakes on labelled training data ----------
tr = torch.load("vocab_gate_train.pt", weights_only=False)["logits"].float()
df = pd.read_csv("./data/train_data.csv")
y = torch.tensor(df["superclass_index"].values)
top1 = tr.argmax(-1)
grp = torch.tensor([GROUP[int(i)] for i in top1])
wrong = (grp != y).nonzero().flatten()
print(f"=== gate errors on {len(df)} TRAINING images: {len(wrong)} ({100*len(wrong)/len(df):.2f}%) ===")
for i in wrong.tolist():
    print(f"  {df['image'][i]:>10}  true={NAMES[int(y[i])]:7s} pred={NAMES[int(grp[i])]:7s} "
          f"-> matched ImageNet #{int(top1[i])} '{lem[int(top1[i])]}'")

# which ImageNet classes absorb the errors
print("\n  ImageNet classes the mistakes land on:")
for c, n in collections.Counter(int(top1[i]) for i in wrong.tolist()).most_common(10):
    print(f"    #{c:4d} {lem[c][:60]:60s} x{n}  -> group {NAMES[GROUP[c]]}")

# ---------- 2. test-set decision margins ----------
te = torch.load("vocab_gate_test.pt", weights_only=False)["logits"].float()
t_top1 = te.argmax(-1)
t_grp = torch.tensor([GROUP[int(i)] for i in t_top1])
seen_cols = torch.tensor([i for i in range(1000) if GROUP[i] != 3])
nov_cols = torch.tensor([i for i in range(1000) if GROUP[i] == 3])
best_seen = te[:, seen_cols].max(-1).values
best_nov = te[:, nov_cols].max(-1).values
margin = best_seen - best_nov          # >0 => seen superclass wins
print(f"\n=== TEST decision margins (n={len(te)}) ===")
print(f"  predicted novel: {int((t_grp==3).sum())} ({100*(t_grp==3).float().mean():.2f}%)")
for q in [0.005, 0.01, 0.02, 0.05]:
    lo, hi = torch.quantile(margin.abs(), torch.tensor(q)), None
    n_close = int((margin.abs() <= lo).sum())
    print(f"    |margin| <= {lo:.4f}: {n_close:4d} images ({100*n_close/len(te):.2f}%) sit near the boundary")
flip = (margin.abs() <= torch.quantile(margin.abs(), torch.tensor(0.01)))
print(f"\n  if the ~53 leaderboard errors are the closest calls, they live in this band.")
print(f"  margin percentiles: p1 {torch.quantile(margin.abs(),torch.tensor(0.01)):.4f} "
      f"p5 {torch.quantile(margin.abs(),torch.tensor(0.05)):.4f} "
      f"median {margin.abs().median():.4f}")

# which ImageNet names the test novels match -- sanity on the 'other' bucket
print("\n=== top ImageNet names for test images predicted NOVEL ===")
nv = t_top1[t_grp == 3]
for c, n in collections.Counter(nv.tolist()).most_common(15):
    print(f"    #{c:4d} {lem[c][:58]:58s} x{n}")
