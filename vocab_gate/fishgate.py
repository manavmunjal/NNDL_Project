"""Compare 'novel = not seen' against 'novel = positively matches a fish'."""
import torch, pandas as pd, json, numpy as np, collections
from timm.data import ImageNetInfo
info = ImageNetInfo(); lem=[info.index_to_description(i,detailed=True).split(":")[0] for i in range(1000)]
GROUP={int(k):int(v) for k,v in json.load(open("vocab_maps.json"))["group"].items()}
SEEN=[i for i in range(1000) if GROUP[i]!=3]
FISH=sorted(set(range(0,7))|set(range(389,398)))     # sharks/rays/tench/goldfish + eel..puffer
print("FISH vocabulary:"); [print(f"   #{i:3d} {lem[i][:55]}") for i in FISH]

tr=torch.load("vocab_gate_train.pt",weights_only=False)["logits"].float()
te=torch.load("vocab_gate_test.pt",weights_only=False)["logits"].float()
df=pd.read_csv("./data/train_data.csv"); y=torch.tensor(df["superclass_index"].values)

def assess(L, label, y=None):
    seen_best, seen_arg = L[:,SEEN].max(-1)
    fish_best = L[:,FISH].max(-1).values
    other_best = L.max(-1).values
    out={}
    # A: current rule -- novel when the global argmax is outside bird/dog/reptile
    a_nov = torch.tensor([GROUP[int(i)]==3 for i in L.argmax(-1)])
    # B: fish rule -- novel when fish beats every seen-superclass name
    b_nov = fish_best > seen_best
    for nm, nov in [("A not-seen", a_nov), ("B fish-positive", b_nov)]:
        pred = torch.where(nov, torch.tensor(3), torch.tensor([GROUP[SEEN[int(j)]] for j in seen_arg]))
        if y is not None:
            acc=100*(pred==y).float().mean(); fn=100*nov.float().mean()
            print(f"  {label} {nm:16s}: superclass acc {acc:6.2f}%  false-novel {fn:5.2f}% ({int(nov.sum())} imgs)")
        else:
            print(f"  {label} {nm:16s}: novel rate {100*nov.float().mean():5.2f}% ({int(nov.sum())})  target 28.27% (3160)")
        out[nm]=(pred,nov)
    return out

print("\n=== TRAINING (all known superclasses; novel = error) ===")
assess(tr,"train",y)
print("\n=== TEST ===")
res=assess(te,"test")
a_nov=res["A not-seen"][1]; b_nov=res["B fish-positive"][1]
print(f"\n  A and B disagree on {int((a_nov!=b_nov).sum())} test images")
dis=(a_nov&~b_nov).nonzero().flatten()
print(f"  called novel by A but NOT by B: {len(dis)} -- what they matched:")
for c,n in collections.Counter(int(te[i].argmax()) for i in dis.tolist()).most_common(12):
    print(f"     #{c:4d} {lem[c][:52]:52s} x{n}")
dis2=(b_nov&~a_nov).nonzero().flatten()
print(f"  called novel by B but NOT by A: {len(dis2)}")
for c,n in collections.Counter(int(te[i].argmax()) for i in dis2.tolist()).most_common(8):
    print(f"     #{c:4d} {lem[c][:52]:52s} x{n}")
torch.save({"a_nov":a_nov,"b_nov":b_nov,
            "seen_pred":torch.tensor([GROUP[SEEN[int(j)]] for j in te[:,SEEN].max(-1).indices])},"gate_variants.pt")
