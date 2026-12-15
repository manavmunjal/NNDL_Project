import torch, pandas as pd, json, collections, numpy as np
from timm.data import ImageNetInfo
info=ImageNetInfo(); lem=[info.index_to_description(i,detailed=True).split(":")[0] for i in range(1000)]
GROUP={int(k):int(v) for k,v in json.load(open("vocab_maps.json"))["group"].items()}
SEEN=[i for i in range(1000) if GROUP[i]!=3]
FISH=sorted(set(range(0,7))|set(range(389,398)))
# marine classes CLIP reaches for when shown sea dragons / reef fish
AQUA=[107,108,109,115,329,973]   # jellyfish, sea anemone, brain coral, sea slug, sea cucumber, coral reef
print("added aquatic names:"); [print(f"   #{i:3d} {lem[i][:50]}") for i in AQUA]
NOV=sorted(set(FISH)|set(AQUA))

tr=torch.load("vocab_gate_train.pt",weights_only=False)["logits"].float()
te=torch.load("vocab_gate_test.pt",weights_only=False)["logits"].float()
df=pd.read_csv("./data/train_data.csv"); y=torch.tensor(df["superclass_index"].values)

for nm, cols in [("B fish only",FISH),("D fish+aquatic",NOV)]:
    for lab,L,yy in [("TRAIN",tr,y),("TEST",te,None)]:
        sb,sa=L[:,SEEN].max(-1); nb=L[:,cols].max(-1).values
        nov=nb>sb
        pred=torch.where(nov,torch.tensor(3),torch.tensor([GROUP[SEEN[int(j)]] for j in sa]))
        if yy is not None:
            print(f"  {nm:15s} {lab}: acc {100*(pred==yy).float().mean():6.2f}%  false-novel {int(nov.sum())}")
        else:
            print(f"  {nm:15s} {lab}: novel {int(nov.sum())} ({100*nov.float().mean():.2f}%)  target 3160 (28.27%)")

sb,sa=te[:,SEEN].max(-1)
d_nov=(te[:,NOV].max(-1).values>sb).numpy()
b_nov=(te[:,FISH].max(-1).values>sb).numpy()
a=pd.read_csv("submission_gate_v1.csv")
a_nov=(a.superclass_index.values==3)
print(f"\nD vs B differ: {int((d_nov!=b_nov).sum())}   D vs A differ: {int((d_nov!=a_nov).sum())}")
add=np.where(d_nov&~b_nov)[0]
print(f"D recovers {len(add)} that B dropped:", [a.image[i] for i in add][:12])
sup=np.array([GROUP[SEEN[int(j)]] for j in sa]); sup[d_nov]=3
old=pd.read_csv("old_submission.csv"); sub=old.subclass_index.values.copy(); sub[sup==3]=87
td=pd.read_csv("./data/train_data.csv"); s2s=td.groupby("subclass_index")["superclass_index"].agg(lambda s:s.mode()[0]).to_dict()
mm=np.array([(s!=87) and (s2s.get(int(s),-1)!=int(p)) for s,p in zip(sub,sup)]); sub[mm]=87
out=pd.DataFrame({"image":a.image,"superclass_index":sup,"subclass_index":sub})
assert len(out)==11180 and out.isna().sum().sum()==0
out.to_csv("submission_gate_v4.csv",index=False)
print(f"\nv4: novel {int((sup==3).sum())} | changed vs v1(rank9) {int((sup!=a.superclass_index.values).sum())}")
