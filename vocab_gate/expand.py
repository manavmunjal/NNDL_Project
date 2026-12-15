"""Expand the novelty vocabulary beyond ImageNet-1k using cached ViT-H image features.

Hard constraint: any added name must keep FALSE NOVELS ON TRAINING AT ZERO. Training
images are all bird/dog/reptile, so a name that pulls any of them across the boundary
is semantically wrong and is rejected regardless of what it does to the test count.
"""
import torch, torch.nn.functional as F, pandas as pd, json, numpy as np, open_clip
from timm.data import ImageNetInfo

dev = torch.device("cpu")
info = ImageNetInfo(); lem=[info.index_to_description(i,detailed=True).split(":")[0] for i in range(1000)]
GROUP={int(k):int(v) for k,v in json.load(open("vocab_maps.json"))["group"].items()}
SEEN_IDX=[i for i in range(1000) if GROUP[i]!=3]
FISH_IDX=sorted(set(range(0,7))|set(range(389,398)))
AQUA_IDX=[107,108,109,115,329,973]

Ztr=torch.load("feat_vith_train.pt",weights_only=False).float()
Zte=torch.load("feat_vith_test.pt",weights_only=False).float()
W=torch.load("textclf_ViT-H-14-quickgelu_dfn5b.pt",weights_only=False).float()   # [D,1000]
print("features",tuple(Ztr.shape),tuple(Zte.shape),"| cached text clf",tuple(W.shape))

EXTRA=["angelfish","clownfish","seahorse","leafy sea dragon","grouper","wrasse","parrotfish",
 "butterflyfish","moray eel","manta ray","catfish","carp","trout","bass fish","snapper","tuna",
 "swordfish","marlin","pike fish","perch fish","guppy","betta fish","koi fish","piranha",
 "seabream","mackerel","herring","sardine","flounder","halibut","cod fish","eel fish",
 "reef fish","tropical fish","school of fish","a fish swimming underwater","deep sea fish",
 "ray fish","shark","skate fish","sunfish","triggerfish","boxfish","pipefish","blenny","goby"]
tok=open_clip.get_tokenizer("ViT-H-14-quickgelu")
model,_,_=open_clip.create_model_and_transforms("ViT-H-14-quickgelu",pretrained="dfn5b")
model=model.to(dev).eval()
TPL=["a photo of a {}.","a photo of the {}.","a close-up photo of a {}.","a bright photo of a {}.",
     "a photo of one {}.","a cropped photo of a {}.","a nature photograph of a {}.","itap of a {}."]
with torch.no_grad():
    E=[]
    for n in EXTRA:
        t=tok([x.format(n) for x in TPL]).to(dev)
        e=F.normalize(model.encode_text(t).float(),dim=-1).mean(0)
        E.append(F.normalize(e,dim=0))
    E=torch.stack(E,dim=1)
print("extra text embeddings:",tuple(E.shape))

def scores(Z):
    base=Z@W            # [N,1000]
    ext=Z@E             # [N,len(EXTRA)]
    return base,ext
btr,etr=scores(Ztr); bte,ete=scores(Zte)
y=torch.tensor(pd.read_csv("./data/train_data.csv")["superclass_index"].values)

seen_tr=btr[:,SEEN_IDX].max(-1).values; seen_te,seen_arg=bte[:,SEEN_IDX].max(-1)
novD_tr=btr[:,FISH_IDX+AQUA_IDX].max(-1).values
novD_te=bte[:,FISH_IDX+AQUA_IDX].max(-1).values
print(f"\nrule D baseline -> train false-novels {int((novD_tr>seen_tr).sum())}, test novel {int((novD_te>seen_te).sum())}")

print("\nscreening each added name (reject if it creates ANY training false novel):")
keep=[]
for j,n in enumerate(EXTRA):
    fn=int((torch.maximum(novD_tr,etr[:,j])>seen_tr).sum())
    gain=int((torch.maximum(novD_te,ete[:,j])>seen_te).sum())-int((novD_te>seen_te).sum())
    flag="REJECT" if fn>0 else ("keep" if gain>0 else "no-op")
    if fn==0 and gain>0: keep.append(j)
    if fn>0 or gain>0: print(f"   {n:32s} train-false-novel {fn:2d}  test +{gain:3d}  {flag}")

if keep:
    novE_tr=torch.maximum(novD_tr,etr[:,keep].max(-1).values)
    novE_te=torch.maximum(novD_te,ete[:,keep].max(-1).values)
    print(f"\nrule E (D + {len(keep)} accepted names): train false-novels {int((novE_tr>seen_tr).sum())}"
          f" | test novel {int((novE_te>seen_te).sum())} (target 3160)")
    nov=(novE_te>seen_te).numpy()
    sup=np.array([GROUP[SEEN_IDX[int(j)]] for j in seen_arg]); sup[nov]=3
    v4=pd.read_csv("submission_gate_v4.csv")
    print(f"   changed vs v4: {int((sup!=v4.superclass_index.values).sum())}")
    old=pd.read_csv("old_submission.csv"); sub=old.subclass_index.values.copy(); sub[sup==3]=87
    td=pd.read_csv("./data/train_data.csv"); s2s=td.groupby("subclass_index")["superclass_index"].agg(lambda s:s.mode()[0]).to_dict()
    mm=np.array([(s!=87) and (s2s.get(int(s),-1)!=int(p)) for s,p in zip(sub,sup)]); sub[mm]=87
    pd.DataFrame({"image":v4.image,"superclass_index":sup,"subclass_index":sub}).to_csv("submission_gate_v5.csv",index=False)
    torch.save({"keep":[EXTRA[j] for j in keep]},"expand_keep.pt")
    print("   wrote submission_gate_v5.csv")
else:
    print("\nno added name both avoided training false novels and gained test novels")
