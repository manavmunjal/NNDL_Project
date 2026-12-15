"""Combine the vocabulary gate's superclass with the existing ensemble's subclass predictions."""
import torch, pandas as pd, json, os, collections, numpy as np

d = torch.load("vocab_gate_test.pt", weights_only=False)
L, names = d["logits"].float(), d["names"]
maps = json.load(open("vocab_maps.json"))
GROUP = {int(k): int(v) for k, v in maps["group"].items()}

top1 = L.argmax(-1)
gate_sup = np.array([GROUP[int(i)] for i in top1])

old = pd.read_csv("old_submission.csv")
assert len(old) == len(names) == 11180, (len(old), len(names))
assert list(old["image"]) == list(names), "row order mismatch between gate and old submission"
old_sup = old["superclass_index"].values
old_sub = old["subclass_index"].values

new_sup = gate_sup.copy()
new_sub = old_sub.copy()
new_sub[new_sup == 3] = 87                      # novel superclass implies novel subclass

# a seen subclass must belong to the predicted superclass; otherwise fall back to novel
td = pd.read_csv("./data/train_data.csv")
sub2sup = td.groupby("subclass_index")["superclass_index"].agg(lambda s: s.mode()[0]).to_dict()
mismatch = np.array([(s != 87) and (sub2sup.get(int(s), -1) != int(p))
                     for s, p in zip(new_sub, new_sup)])
new_sub[mismatch] = 87

print(f"superclass changed on {int((new_sup != old_sup).sum())} / 11180 images")
print(f"  old super dist: {dict(sorted(collections.Counter(old_sup.tolist()).items()))}")
print(f"  new super dist: {dict(sorted(collections.Counter(new_sup.tolist()).items()))}")
print(f"  new novel-super rate: {100*(new_sup==3).mean():.2f}%  (target 28.27%)")
print(f"subclass changed on {int((new_sub != old_sub).sum())} images "
      f"({int(mismatch.sum())} from taxonomy mismatch)")
print(f"  old novel-sub rate: {100*(old_sub==87).mean():.2f}%")
print(f"  new novel-sub rate: {100*(new_sub==87).mean():.2f}%  (target 78.75%)")
print(f"  unique seen subclasses predicted: {len(set(new_sub.tolist()) - {87})} / 87")

out = pd.DataFrame({"image": names, "superclass_index": new_sup, "subclass_index": new_sub})
assert out["superclass_index"].between(0, 3).all() and out["subclass_index"].between(0, 87).all()
assert out.isna().sum().sum() == 0
out.to_csv("submission_gate_v1.csv", index=False)
print(f"\nwrote submission_gate_v1.csv ({len(out)} rows)")
