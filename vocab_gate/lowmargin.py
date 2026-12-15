import torch, pandas as pd, json, numpy as np, os
from PIL import Image, ImageDraw
from timm.data import ImageNetInfo
info=ImageNetInfo(); lem=[info.index_to_description(i,detailed=True).split(":")[0].split(",")[0] for i in range(1000)]
GROUP={int(k):int(v) for k,v in json.load(open("vocab_maps.json"))["group"].items()}
G={g:[i for i in range(1000) if GROUP[i]==g] for g in [0,1,2]}
NM={0:"bird",1:"dog",2:"rept"}
te=torch.load("vocab_gate_test.pt",weights_only=False)["logits"].float()
v5=pd.read_csv("submission_gate_v5.csv")
bt=torch.stack([te[:,G[g]].max(-1).values for g in [0,1,2]],1)
srt=bt.sort(-1,descending=True)
marg=(srt.values[:,0]-srt.values[:,1]).numpy()
seen=np.where(v5.superclass_index.values!=3)[0]
order=seen[np.argsort(marg[seen])][:18]
S=186
cols=6; rows=(len(order)+cols-1)//cols
im=Image.new("RGB",(cols*S,rows*(S+30)),(255,255,255)); d=ImageDraw.Draw(im)
for k,i in enumerate(order):
    t=Image.open(os.path.join("./data/test_images",v5.image[i])).convert("RGB").resize((S,S),Image.LANCZOS)
    c,r=k%cols,k//cols; im.paste(t,(c*S,r*(S+30)+30))
    g1,g2=int(srt.indices[i,0]),int(srt.indices[i,1])
    d.text((c*S+2,2), f"{v5.image[i]} m={marg[i]:.3f}", fill=(0,0,0))
    d.text((c*S+2,12), f"{NM[g1]}:{lem[G[g1][int(te[i,G[g1]].argmax())]][:12]}", fill=(0,110,0))
    d.text((c*S+2,21), f"{NM[g2]}:{lem[G[g2][int(te[i,G[g2]].argmax())]][:12]}", fill=(170,0,0))
im.save("lowmargin.png"); print("saved",im.size)
print("images:",[v5.image[i] for i in order])
