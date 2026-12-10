import os
import argparse
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from train_and_benchmark import HierarchicalOpenSetModel, VirtualNoveltyCalibrator, load_raw_records, create_open_set_splits

class TestDataset(Dataset):
    def __init__(self, img_dir, img_list, transform, img_size=128):
        self.img_dir = img_dir
        self.img_list = img_list
        self.transform = transform
        self.img_size = img_size

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        name = self.img_list[idx]
        img_path = os.path.join(self.img_dir, name)
        if os.path.exists(img_path):
            img = Image.open(img_path).convert("RGB")
            is_valid = True
        else:
            img = Image.new("RGB", (self.img_size, self.img_size), color=(128, 128, 128))
            is_valid = False
        return self.transform(img), name, is_valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="best_model.pt")
    parser.add_argument("--test_dir", type=str, default="test_images")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_csv", type=str, default="submission_predictions.csv")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--img_size", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint {args.checkpoint} on {device}...")

    ckpt = torch.load(args.checkpoint, map_location=device)
    saved_args = ckpt["args"]

    # Reconstruct class mapping
    records = load_raw_records(args.data_dir)
    _, _, _, _, K_sup, K_sub = create_open_set_splits(records)

    model = HierarchicalOpenSetModel(
        saved_args.get("backbone", "convnext_tiny.fb_in22k"),
        K_sup,
        K_sub,
        use_adapters=not saved_args.get("no_adapters", False)
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    feat_dim = model.backbone.num_features
    calibrator = VirtualNoveltyCalibrator(
        feat_dim,
        use_vim=not saved_args.get("no_vim", False),
        use_coupling=not saved_args.get("no_coupling", False)
    ).to(device)
    calibrator.load_state_dict(ckpt["calibrator_state"])
    calibrator.eval()

    # Find test images from example_test_predictions.csv or directory
    if os.path.exists("example_test_predictions.csv"):
        ex_df = pd.read_csv("example_test_predictions.csv")
        test_images = ex_df["image"].tolist()
    else:
        test_images = sorted([
            f for f in os.listdir(args.test_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

    print(f"Total test images to predict: {len(test_images)}")

    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    loader = DataLoader(
        TestDataset(args.test_dir, test_images, eval_tf, img_size=args.img_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    pred_records = []
    with torch.no_grad():
        for imgs, names, valids in tqdm(loader, desc="Generating Predictions"):
            imgs = imgs.to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                l_sup, l_sub, h_sup, h_sub = model(imgs)
            l_sup, l_sub, h_sup, h_sub = l_sup.float(), l_sub.float(), h_sup.float(), h_sub.float()
            p_sup, p_sub = calibrator.coupled_probabilities(l_sup, l_sub, h_sup, h_sub)

            pred_sup = p_sup.argmax(dim=-1).cpu().tolist()
            pred_sub = p_sub.argmax(dim=-1).cpu().tolist()

            for name, s_idx, sub_idx, valid in zip(names, pred_sup, pred_sub, valids):
                # If image wasn't in test_images zip, default to novel class
                final_s = int(s_idx) if valid else 3
                final_sub = int(sub_idx) if valid else K_sub
                pred_records.append({
                    "image": name,
                    "superclass_index": final_s,
                    "subclass_index": final_sub
                })

    df = pd.DataFrame(pred_records)
    df.to_csv(args.output_csv, index=False)
    print(f"\nSuccessfully saved {len(df)} predictions to {args.output_csv}")
    print("\nSample predictions:")
    print(df.head(10))
    print(f"\nSubclass distribution (top 5 classes):")
    print(df['subclass_index'].value_counts().head(5))
    print(f"\nSuperclass distribution:")
    print(df['superclass_index'].value_counts())

if __name__ == "__main__":
    main()
