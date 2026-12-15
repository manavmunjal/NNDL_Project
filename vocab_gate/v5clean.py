"""v5 = v4 with an extended fish vocabulary. Seen-class decisions come from the SAME
logits used for v4 so only the novelty side can change."""
import torch, torch.nn.functional as F, pandas as pd, json, numpy as np, open_clip
GROUP={int(k):int(v) for k,v in json.load(open("vocab_maps.json"))["group"].items()}
SEEN=[i for i in range(1000) if GROUP[i]!=3]
NOV=sorted(set(range(0,7))|set(range(389,398))|{107,108,109,115,329,973})
KEEP=torch.load("expand_keep.pt",weights_only=False)["keep"]
print("extra names kept:",KEEP)

te=torch.load("vocab_gate_test.pt",weights_only=False)["logits"].float()   # same source as v4
tr=torch.load("vocab_gate_train.pt",weights_only=False)["logits"].float()
Zte=torch.load("feat_vith_test.pt",weights_only=False).float()
Ztr=torch.load("feat_vith_train.pt",weights_only=False).float()

tok=open_clip.get_tokenizer("ViT-H-14-quickgelu")
model,_,_=open_clip.create_model_and_transforms("ViT-H-14-quickgelu",pretrained="dfn5b"); model.eval()
TPL=["a photo of a {}.","a photo of the {}.","a close-up photo of a {}.","a bright photo of a {}.",
     "a photo of one {}.","a cropped photo of a {}.","a nature photograph of a {}.","itap of a {}."]
with torch.no_grad():
    E=torch.stack([F.normalize(F.normalize(model.encode_text(tok([t.format(n) for t in TPL])).float(),dim=-1).mean(0),dim=0) for n in KEEP],dim=1)

seen_te,seen_arg=te[:,SEEN].max(-1); seen_tr=tr[:,SEEN].max(-1).values
nov_te=torch.maximum(te[:,NOV].max(-1).values,(Zte@E).max(-1).values)
nov_tr=torch.maximum(tr[:,NOV].max(-1).values,(Ztr@E).max(-1).values)
print(f"train false-novels: {int((nov_tr>seen_tr).sum())} (must be 0)")
nov=(nov_te>seen_te).numpy()
sup=np.array([GROUP[SEEN[int(j)]] for j in seen_arg]); sup[nov]=3

v4=pd.read_csv("submission_gate_v4.csv")
ch=np.where(sup!=v4.superclass_index.values)[0]
print(f"test novel {int(nov.sum())} (v4 had 3148, target 3160) | changed vs v4: {len(ch)}")
for i in ch: print(f"   {v4.image[i]:>10}  v4={v4.superclass_index[i]} -> v5={sup[i]}")
old=pd.read_csv("old_submission.csv"); sub=old.subclass_index.values.copy(); sub[sup==3]=87
td=pd.read_csv("./data/train_data.csv"); s2s=td.groupby("subclass_index")["superclass_index"].agg(lambda s:s.mode()[0]).to_dict()
mm=np.array([(s!=87) and (s2s.get(int(s),-1)!=int(p)) for s,p in zip(sub,sup)]); sub[mm]=87
out=pd.DataFrame({"image":v4.image,"superclass_index":sup,"subclass_index":sub})
assert len(out)==11180 and out.isna().sum().sum()==0
assert out.superclass_index.between(0,3).all() and out.subclass_index.between(0,87).all()
out.to_csv("submission_gate_v5.csv",index=False); print("wrote submission_gate_v5.csv")
