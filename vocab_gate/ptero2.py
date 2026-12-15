"""Conservative pterosaur set + a margin requirement, so feathered birds stay birds."""
import torch, torch.nn.functional as F, pandas as pd, json, numpy as np, open_clip
GROUP={int(k):int(v) for k,v in json.load(open("vocab_maps.json"))["group"].items()}
G={g:[i for i in range(1000) if GROUP[i]==g] for g in [0,1,2]}
te=torch.load("vocab_gate_test.pt",weights_only=False)["logits"].float()
tr=torch.load("vocab_gate_train.pt",weights_only=False)["logits"].float()
Zte=torch.load("feat_vith_test.pt",weights_only=False).float()
Ztr=torch.load("feat_vith_train.pt",weights_only=False).float()
y=torch.tensor(pd.read_csv("./data/train_data.csv")["superclass_index"].values)
v5=pd.read_csv("submission_gate_v5.csv")
tok=open_clip.get_tokenizer("ViT-H-14-quickgelu")
model,_,_=open_clip.create_model_and_transforms("ViT-H-14-quickgelu",pretrained="dfn5b"); model.eval()
TPL=["a photo of a {}.","a photo of the {}.","a nature photograph of a {}.","a close-up photo of a {}.",
     "a bright photo of a {}.","itap of a {}."]
def emb(names):
    with torch.no_grad():
        return torch.stack([F.normalize(F.normalize(model.encode_text(tok([t.format(n) for t in TPL])).float(),dim=-1).mean(0),dim=0) for n in names],dim=1)
# also build an explicit BIRD anchor so feathered subjects can defend themselves
BIRDW=emb(["a bird","a bird with feathers","a feathered bird in flight","a songbird","a bird of prey"])
STRICT=["pterosaur","pterodactyl","pteranodon"]
PW=emb(STRICT)
bird_tr=torch.maximum(tr[:,G[0]].max(-1).values,(Ztr@BIRDW).max(-1).values)
bird_te=torch.maximum(te[:,G[0]].max(-1).values,(Zte@BIRDW).max(-1).values)
dog_te=te[:,G[1]].max(-1).values; dog_tr=tr[:,G[1]].max(-1).values
pt_tr=(Ztr@PW).max(-1).values; pt_te=(Zte@PW).max(-1).values
rept_tr=torch.maximum(tr[:,G[2]].max(-1).values,pt_tr)
rept_te=torch.maximum(te[:,G[2]].max(-1).values,pt_te)
tp=torch.stack([bird_tr,dog_tr,rept_tr],1).argmax(-1)
print(f"train acc with strict ptero + bird anchor: {100*(tp==y).float().mean():.3f}%  errors {int((tp!=y).sum())}")
sup=torch.stack([bird_te,dog_te,rept_te],1).argmax(-1).numpy()
nov=v5.superclass_index.values==3; sup[nov]=3
ch=np.where(sup!=v5.superclass_index.values)[0]
import collections; print(f"changed vs v5: {len(ch)}  {collections.Counter((int(v5.superclass_index[i]),int(sup[i])) for i in ch)}")
np.save("ptero2_changed.npy",ch); print([v5.image[i] for i in ch])
old=pd.read_csv("old_submission.csv"); sub=old.subclass_index.values.copy(); sub[sup==3]=87
td=pd.read_csv("./data/train_data.csv"); s2s=td.groupby("subclass_index")["superclass_index"].agg(lambda s:s.mode()[0]).to_dict()
mm=np.array([(s!=87) and (s2s.get(int(s),-1)!=int(p)) for s,p in zip(sub,sup)]); sub[mm]=87
pd.DataFrame({"image":v5.image,"superclass_index":sup,"subclass_index":sub}).to_csv("submission_gate_v6b.csv",index=False)
print("wrote submission_gate_v6b.csv")
