"""Where is the gate's bird/dog/reptile choice weak, and does group-aggregated scoring beat argmax?"""
import torch, pandas as pd, json, numpy as np, collections
from timm.data import ImageNetInfo
info=ImageNetInfo(); lem=[info.index_to_description(i,detailed=True).split(":")[0] for i in range(1000)]
GROUP={int(k):int(v) for k,v in json.load(open("vocab_maps.json"))["group"].items()}
G={g:[i for i in range(1000) if GROUP[i]==g] for g in [0,1,2]}
tr=torch.load("vocab_gate_train.pt",weights_only=False)["logits"].float()
te=torch.load("vocab_gate_test.pt",weights_only=False)["logits"].float()
y=torch.tensor(pd.read_csv("./data/train_data.csv")["superclass_index"].values)

# strategy 1 (current): single best name wins
best=torch.stack([tr[:,G[g]].max(-1).values for g in [0,1,2]],1)
p1=best.argmax(-1)
# strategy 2: mean of the group's top-k names (more robust to one odd name)
def topk_mean(L,k):
    return torch.stack([L[:,G[g]].topk(min(k,len(G[g])),dim=-1).values.mean(-1) for g in [0,1,2]],1)
print("=== superclass choice among bird/dog/reptile, TRAINING (n=6288) ===")
print(f"  top-1 (current)      : {100*(p1==y).float().mean():.3f}%   errors {int((p1!=y).sum())}")
for k in [3,5,10,20]:
    pk=topk_mean(tr,k).argmax(-1)
    print(f"  mean of top-{k:<2d}       : {100*(pk==y).float().mean():.3f}%   errors {int((pk!=y).sum())}")
# softmax-weighted group mass
for T in [0.01,0.02,0.05]:
    P=torch.softmax(tr/T,dim=-1)
    pm=torch.stack([P[:,G[g]].sum(-1) for g in [0,1,2]],1).argmax(-1)
    print(f"  group prob mass T={T:<5}: {100*(pm==y).float().mean():.3f}%   errors {int((pm!=y).sum())}")

errs=(p1!=y).nonzero().flatten()
print(f"\n  current top-1 training errors ({len(errs)}):")
df=pd.read_csv("./data/train_data.csv")
NM={0:"bird",1:"dog",2:"reptile"}
for i in errs.tolist()[:12]:
    print(f"    {df['image'][i]:>10} true={NM[int(y[i])]:7s} pred={NM[int(p1[i])]:7s} via '{lem[int(tr[i,G[int(p1[i])]].argmax())][:34]}'")

# margin on test: how many seen-class decisions are near-ties?
bt=torch.stack([te[:,G[g]].max(-1).values for g in [0,1,2]],1)
s=bt.sort(-1,descending=True).values
marg=s[:,0]-s[:,1]
v5=pd.read_csv("submission_gate_v5.csv"); seen_mask=torch.tensor((v5.superclass_index.values!=3))
m=marg[seen_mask]
print(f"\n=== TEST seen-superclass decision margins (n={int(seen_mask.sum())}) ===")
for q in [0.002,0.005,0.01,0.02]:
    t=torch.quantile(m,torch.tensor(q)); print(f"   margin <= {t:.4f}: {int((m<=t).sum()):4d} images")
