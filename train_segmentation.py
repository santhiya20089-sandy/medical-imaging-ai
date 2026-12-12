"""Fine-tune Mask R-CNN on images with binary masks (e.g. brain MRI tumors).

CSV columns: image_path, mask_path   (mask: non-zero pixels = abnormal region)
Run: python train_segmentation.py --csv data/seg_train.csv --val_csv data/seg_val.csv
"""
import argparse
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor
from segmentation import build_maskrcnn, dice_score, segment

class SegDataset(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["image_path"]).convert("RGB")
        mask = (np.array(Image.open(row["mask_path"]).convert("L")) > 0).astype(np.uint8)
        ys, xs = np.where(mask)
        if len(xs) == 0:  # healthy slice: no objects
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            masks = torch.zeros((0,) + mask.shape, dtype=torch.uint8)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=torch.float32)
            masks = torch.from_numpy(mask)[None]
            labels = torch.ones((1,), dtype=torch.int64)
        target = {"boxes": boxes, "labels": labels, "masks": masks}
        return to_tensor(img), target

def collate(batch):
    return tuple(zip(*batch))

@torch.no_grad()
def validate(model, ds, dev):
    scores = []
    for img, tgt in ds:
        pred = segment(model, img.to(dev))
        gt = tgt["masks"].any(0).numpy() if len(tgt["masks"]) else np.zeros(img.shape[1:], bool)
        scores.append(dice_score(pred, gt))
    return float(np.mean(scores))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--val_csv", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out", default="maskrcnn.pth")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds, val_ds = SegDataset(a.csv), SegDataset(a.val_csv)
    loader = DataLoader(train_ds, batch_size=2, shuffle=True, collate_fn=collate, num_workers=2)
    model = build_maskrcnn().to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=5e-4)

    best = 0
    for ep in range(a.epochs):
        model.train()
        for imgs, tgts in loader:
            imgs = [i.to(dev) for i in imgs]
            tgts = [{k: v.to(dev) for k, v in t.items()} for t in tgts]
            loss = sum(model(imgs, tgts).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
        dice = validate(model, val_ds, dev)
        print(f"epoch {ep+1}: val Dice {dice:.4f}")
        if dice > best:
            best = dice
            torch.save(model.state_dict(), a.out)

if __name__ == "__main__":
    main()
