import torch, pandas as pd, json, numpy as np, os
from PIL import Image, ImageDraw
from timm.data import ImageNetInfo
info=ImageNetInfo(); lem=[info.index_to_description(i,detailed=True).split(":")[0].split(",")[0] for i in range(1000)]
a=pd.read_csv("submission_gate_v1.csv"); b=pd.read_csv("submission_gate_v3.csv")
L=torch.load("vocab_gate_test.pt",weights_only=False)["logits"].float()
top1=L.argmax(-1)
NAMES={0:"bird",1:"dog",2:"reptile",3:"NOVEL"}
diff=np.where(a.superclass_index.values!=b.superclass_index.values)[0]
print("disputed:",len(diff))

def grid(idxs, fname, cols=7, S=112):
    rows=(len(idxs)+cols-1)//cols
    im=Image.new("RGB",(cols*S,rows*(S+26)),(255,255,255)); d=ImageDraw.Draw(im)
    for k,i in enumerate(idxs):
        p=os.path.join("./data/test_images", a.image[i])
        t=Image.open(p).convert("RGB").resize((S,S), Image.LANCZOS)
        c,r=k%cols,k//cols
        im.paste(t,(c*S, r*(S+26)+26))
        d.text((c*S+2, r*(S+26)+2), f"{a.image[i]}", fill=(0,0,0))
        d.text((c*S+2, r*(S+26)+13), f"{lem[int(top1[i])][:17]}", fill=(180,0,0))
    im.save(fname); print("saved",fname,im.size)

grid(list(diff), "disputed.png")
# control: images BOTH rules call novel (expected: fish)
both=np.where((a.superclass_index.values==3)&(b.superclass_index.values==3))[0]
rng=np.random.default_rng(0)
grid(list(rng.choice(both,21,replace=False)), "both_novel.png")
