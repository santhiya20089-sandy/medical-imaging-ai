import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import models
from config import LABELS, LR, BATCH_SIZE, CHECKPOINT
from dataset import ChestXrayDataset

def build_model(pretrained=True):
    w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, len(LABELS))
    return m

@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(dev))).cpu().numpy())
        ys.append(y.numpy())
    ys, ps = np.vstack(ys), np.vstack(ps)
    aucs = [roc_auc_score(ys[:, i], ps[:, i]) for i in range(ys.shape[1]) if 0 < ys[:, i].sum() < len(ys)]
    return float(np.mean(aucs))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--val_csv", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = DataLoader(ChestXrayDataset(a.csv, True), BATCH_SIZE, shuffle=True, num_workers=2)
    va = DataLoader(ChestXrayDataset(a.val_csv), BATCH_SIZE, num_workers=2)
    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()
    best = 0
    for ep in range(a.epochs):
        model.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        auc = evaluate(model, va, dev)
        print(f"epoch {ep+1}: val mean AUC {auc:.4f}")
        if auc > best:
            best = auc
            torch.save(model.state_dict(), CHECKPOINT)

if __name__ == "__main__":
    main()
