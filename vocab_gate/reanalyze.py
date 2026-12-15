"""Re-score the cached ImageNet-1k logits with corrected group and name mappings."""
import torch, pandas as pd, numpy as np, re, collections, json
from timm.data import ImageNetInfo

d = torch.load("vocab_gate_train.pt", weights_only=False)
L = d["logits"].float()
info = ImageNetInfo()
lemmas = [info.index_to_description(i, detailed=True) for i in range(1000)]
print("sample raw lemmas:", lemmas[199], "|", lemmas[24], "|", lemmas[36])

def norm(s): return re.sub(r"\s+", " ", s.strip().lower())
lemma_idx = {norm(l): i for i, l in enumerate(lemmas)}
# also index every individual synonym
syn_idx = {}
for i, l in enumerate(lemmas):
    for part in l.split(","):
        syn_idx.setdefault(norm(part), i)

sm = pd.read_csv("./data/subclass_mapping.csv")
sub_to_in1k, unmatched = {}, []
for _, r in sm.iterrows():
    i = int(r["index"])
    if i >= 87: continue
    nm = norm(str(r["class"]))
    j = lemma_idx.get(nm)
    if j is None:
        for part in str(r["class"]).split(","):
            j = syn_idx.get(norm(part))
            if j is not None: break
    if j is None: unmatched.append((i, r["class"]))
    else: sub_to_in1k[i] = j
print(f"\nmatched {len(sub_to_in1k)}/87 subclasses; unmatched: {unmatched}")
in1k_to_sub = {v: k for k, v in sub_to_in1k.items()}

# CORRECTED grouping: this competition counts amphibians (25-32) as 'reptile'
BIRD = set(range(7, 25)) | set(range(80, 101)) | set(range(127, 147))
REPTILE = set(range(25, 69))          # amphibians 25-32 + turtles/lizards/crocs/snakes 33-68
DOG = set(range(151, 269))
GROUP = {i: (0 if i in BIRD else 1 if i in DOG else 2 if i in REPTILE else 3) for i in range(1000)}
json.dump({"sub_to_in1k": sub_to_in1k, "group": GROUP}, open("vocab_maps.json", "w"))

# sanity: do all 87 seen subclasses land in their competition superclass?
td = pd.read_csv("./data/train_data.csv")
sub2sup = td.groupby("subclass_index")["superclass_index"].agg(lambda s: s.mode()[0]).to_dict()
bad = [(k, lemmas[v], GROUP[v], sub2sup[k]) for k, v in sub_to_in1k.items() if GROUP[v] != sub2sup[k]]
print(f"subclasses whose ImageNet group disagrees with the competition superclass: {len(bad)}")
for b in bad[:10]: print("   ", b)

y_sup = torch.tensor(td["superclass_index"].values)
y_sub = torch.tensor(td["subclass_index"].values)
top1 = L.argmax(-1)
grp = torch.tensor([GROUP[int(i)] for i in top1])
print("\n=== CORRECTED GATE ON TRAINING IMAGES ===")
print(f"  superclass accuracy : {100*(grp==y_sup).float().mean():.2f}%   (was 89.98%)")
print(f"  false-novel rate    : {100*(grp==3).float().mean():.2f}%   (was 10.02%)")
for s, nm in [(0,"bird"),(1,"dog"),(2,"reptile")]:
    m = y_sup == s
    print(f"    {nm:8s} n={int(m.sum()):5d}  acc {100*(grp[m]==s).float().mean():6.2f}%  -> other {100*(grp[m]==3).float().mean():5.2f}%")
exact = torch.tensor([in1k_to_sub.get(int(i), -1) for i in top1])
print(f"  exact subclass top-1 : {100*(exact==y_sub).float().mean():.2f}%   (was 49.75%)")
print(f"  false novel-subclass : {100*(exact==-1).float().mean():.2f}%   (was 43.53%)")

# restricting the vocabulary to the 87 seen names = closed-set subclass accuracy
seen_cols = torch.tensor(sorted(sub_to_in1k.values()))
col_to_sub = torch.tensor([in1k_to_sub[int(c)] for c in seen_cols])
closed = col_to_sub[L[:, seen_cols].argmax(-1)]
print(f"  closed-set subclass (87 names only): {100*(closed==y_sub).float().mean():.2f}%")
