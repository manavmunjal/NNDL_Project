"""Cache L2-normalised ViT-H/14 DFN-5B image embeddings for train and test."""
import os, torch, torch.nn.functional as F, pandas as pd, open_clip
from PIL import Image
from torch.utils.data import Dataset, DataLoader

dev = torch.device("cuda")
model, _, preprocess = open_clip.create_model_and_transforms("ViT-H-14-quickgelu", pretrained="dfn5b")
model = model.to(dev).eval()

class Imgs(Dataset):
    def __init__(self, paths, tf): self.paths, self.tf = paths, tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.tf(Image.open(self.paths[i]).convert("RGB")), i

def dump(paths, out):
    dl = DataLoader(Imgs(paths, preprocess), batch_size=64, shuffle=False, num_workers=8)
    Z = []
    with torch.no_grad():
        for x, _ in dl:
            with torch.amp.autocast("cuda"):
                f = model.encode_image(x.to(dev)).float()
            Z.append(F.normalize(f, dim=-1).cpu())
    Z = torch.cat(Z)
    torch.save(Z.half(), out)
    print(out, tuple(Z.shape), flush=True)

df = pd.read_csv("./data/train_data.csv")
dump([os.path.join("./data/train_images", n) for n in df["image"]], "feat_vith_train.pt")
files = sorted(os.listdir("./data/test_images"), key=lambda s: int(os.path.splitext(s)[0]))
dump([os.path.join("./data/test_images", f) for f in files], "feat_vith_test.pt")
print("FEATDUMP COMPLETE", flush=True)
