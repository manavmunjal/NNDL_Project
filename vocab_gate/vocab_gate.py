"""Open-vocabulary superclass/subclass gate.

Zero-shot CLIP over the full ImageNet-1k label set. Each ImageNet class belongs to
bird / dog / reptile (the seen superclasses) or to 'other'. An image whose best-matching
ImageNet name falls in 'other' is a novel superclass; one whose name is outside the 87
training classes is a novel subclass. No training.
"""
import argparse, json, os, sys, torch, torch.nn.functional as F, pandas as pd, numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import open_clip

# Standard contiguous ImageNet-1k groupings.
BIRD = set(range(7, 25)) | set(range(80, 101)) | set(range(127, 147))
REPTILE = set(range(25, 69))          # amphibians 25-32 are labelled 'reptile' here, plus turtles/lizards/crocs/snakes 33-68
DOG = set(range(151, 269))
# Deliberately excluded and therefore 'other': fish 0-6, arachnids 69-74, mammals, objects, etc.
GROUP = {}
for i in range(1000):
    GROUP[i] = 0 if i in BIRD else 1 if i in DOG else 2 if i in REPTILE else 3

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="ViT-H-14-quickgelu")
ap.add_argument("--pretrained", default="dfn5b")
ap.add_argument("--data_dir", default="./data")
ap.add_argument("--batch_size", type=int, default=64)
ap.add_argument("--out", default="vocab_gate")
ap.add_argument("--split", default="train", choices=["train", "test"])
a = ap.parse_args()

dev = torch.device("cuda")
print(f"loading {a.model} / {a.pretrained} ...", flush=True)
model, _, preprocess = open_clip.create_model_and_transforms(a.model, pretrained=a.pretrained)
model = model.to(dev).eval()
tokenizer = open_clip.get_tokenizer(a.model)
names = open_clip.IMAGENET_CLASSNAMES
templates = open_clip.OPENAI_IMAGENET_TEMPLATES
print(f"vocabulary: {len(names)} ImageNet-1k names | {len(templates)} prompt templates")

# ---- map the 87 training subclasses onto ImageNet indices ----
sub_df = pd.read_csv(os.path.join(a.data_dir, "subclass_mapping.csv"))
from timm.data import ImageNetInfo
import re
_info = ImageNetInfo()
# detailed descriptions look like "lemma1, lemma2: dictionary gloss" -- keep only the lemmas
lemmas = [_info.index_to_description(i, detailed=True).split(":")[0] for i in range(1000)]
def norm(s): return re.sub(r"\s+", " ", s.strip().lower().replace("_", " "))
lemma_full = {norm(l): i for i, l in enumerate(lemmas)}
lemma_syn = {}
for i, l in enumerate(lemmas):
    for part in l.split(","):
        lemma_syn.setdefault(norm(part), i)
sub_to_in1k, unmatched = {}, []
for _, r in sub_df.iterrows():
    if int(r["index"]) >= 87:          # 87 == the 'novel' row
        continue
    nm = str(r["class"])
    idx = lemma_full.get(norm(nm))
    if idx is None:
        for part in nm.split(","):
            idx = lemma_syn.get(norm(part))
            if idx is not None:
                break
    if idx is None:
        unmatched.append((int(r["index"]), nm))
    else:
        sub_to_in1k[int(r["index"])] = idx
print(f"matched {len(sub_to_in1k)}/87 subclasses to ImageNet-1k; unmatched: {unmatched}")
in1k_to_sub = {v: k for k, v in sub_to_in1k.items()}

# ---- zero-shot text classifier ----
w_cache = f"textclf_{a.model}_{a.pretrained}.pt"
if os.path.exists(w_cache):
    W = torch.load(w_cache, weights_only=False).to(dev)
    print(f"loaded cached text classifier from {w_cache}")
else:
    with torch.no_grad():
        W = []
        for n in names:
            toks = tokenizer([t(n) for t in templates]).to(dev)
            e = model.encode_text(toks).float()
            e = F.normalize(e, dim=-1).mean(0)
            W.append(F.normalize(e, dim=0))
        W = torch.stack(W, dim=1)      # [D, 1000]
    torch.save(W.cpu(), w_cache)
print("text classifier:", tuple(W.shape))

class Imgs(Dataset):
    def __init__(self, items, tf): self.items, self.tf = items, tf
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        name, path = self.items[i]
        return self.tf(Image.open(path).convert("RGB")), i

if a.split == "train":
    df = pd.read_csv(os.path.join(a.data_dir, "train_data.csv"))
    items = [(r["image"], os.path.join(a.data_dir, "train_images", r["image"])) for _, r in df.iterrows()]
    y_sup = torch.tensor(df["superclass_index"].values)
    y_sub = torch.tensor(df["subclass_index"].values)
else:
    files = sorted(os.listdir(os.path.join(a.data_dir, "test_images")),
                   key=lambda s: int(os.path.splitext(s)[0]))
    items = [(f, os.path.join(a.data_dir, "test_images", f)) for f in files]
    y_sup = y_sub = None

dl = DataLoader(Imgs(items, preprocess), batch_size=a.batch_size, shuffle=False, num_workers=8)
logits = []
with torch.no_grad():
    for x, _ in dl:
        with torch.amp.autocast("cuda"):
            f = model.encode_image(x.to(dev)).float()
        logits.append((F.normalize(f, dim=-1) @ W).cpu())
L = torch.cat(logits)                       # [N, 1000]
print("image-text logits:", tuple(L.shape))
torch.save({"logits": L.half(), "names": [n for n, _ in items],
            "sub_to_in1k": sub_to_in1k, "group": GROUP}, f"{a.out}_{a.split}.pt")

top1 = L.argmax(-1)
grp = torch.tensor([GROUP[int(i)] for i in top1])
if a.split == "train":
    print("\n=== GATE ON TRAINING IMAGES (all are seen superclasses) ===")
    acc = (grp == y_sup).float().mean().item() * 100
    false_novel = (grp == 3).float().mean().item() * 100
    print(f"  superclass accuracy : {acc:.2f}%   <-- proxy for leaderboard 'super seen'")
    print(f"  false-novel rate    : {false_novel:.2f}%")
    for s, nm in [(0, "bird"), (1, "dog"), (2, "reptile")]:
        msk = y_sup == s
        print(f"    {nm:8s} n={int(msk.sum()):5d}  acc {100*(grp[msk]==s).float().mean():.2f}%  "
              f"-> other {100*(grp[msk]==3).float().mean():.2f}%")
    exact = torch.tensor([in1k_to_sub.get(int(i), -1) for i in top1])
    print(f"  exact subclass top-1: {100*(exact == y_sub).float().mean():.2f}%")
    print(f"  predicted-as-novel-subclass rate: {100*(exact == -1).float().mean():.2f}%")
else:
    print("\n=== GATE ON TEST IMAGES ===")
    import collections
    print("  superclass distribution:", dict(sorted(collections.Counter(grp.tolist()).items())))
    print(f"  novel-superclass rate: {100*(grp==3).float().mean():.2f}%  (baseline-implied target 28.27%)")
    exact = torch.tensor([in1k_to_sub.get(int(i), -1) for i in top1])
    print(f"  novel-subclass rate  : {100*(exact==-1).float().mean():.2f}%  (target 78.75%)")
