"""Image-to-report model: ResNet50 encoder + LSTM decoder (baseline).

CSV columns: image_path, report   (e.g. built from Open-I or MIMIC-CXR)
Run: python train_report_model.py --csv data/rep_train.csv --val_csv data/rep_val.csv
Then use generate() to produce a draft report for a new image.
"""
import argparse
import collections
import re
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from dataset import get_transform, load_image
from report_generator import bleu4

PAD, BOS, EOS, UNK = 0, 1, 2, 3

def tokenize(text):
    return re.findall(r"[a-z0-9]+|[.,]", str(text).lower())

class Vocab:
    def __init__(self, texts, min_freq=3):
        counts = collections.Counter(w for t in texts for w in tokenize(t))
        self.itos = ["<pad>", "<bos>", "<eos>", "<unk>"] + [w for w, n in counts.items() if n >= min_freq]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, text, max_len=60):
        ids = [self.stoi.get(w, UNK) for w in tokenize(text)][: max_len - 2]
        return [BOS] + ids + [EOS]

    def decode(self, ids):
        words = []
        for i in ids:
            if i == EOS:
                break
            if i > UNK:
                words.append(self.itos[i])
        return " ".join(words)

class ReportDataset(Dataset):
    def __init__(self, csv_path, vocab, train=False):
        self.df = pd.read_csv(csv_path)
        self.vocab, self.tf = vocab, get_transform(train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = self.tf(load_image(row["image_path"]))
        return img, torch.tensor(self.vocab.encode(row["report"])), row["report"]

def collate(batch):
    imgs, caps, raw = zip(*batch)
    return torch.stack(imgs), pad_sequence(caps, batch_first=True, padding_value=PAD), raw

class ReportModel(nn.Module):
    def __init__(self, vocab_size, embed=256, hidden=512):
        super().__init__()
        enc = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.encoder = nn.Sequential(*list(enc.children())[:-1])  # -> (B, 2048, 1, 1)
        for p in self.encoder.parameters():
            p.requires_grad = False  # train decoder only (fast baseline)
        self.init_h = nn.Linear(2048, hidden)
        self.init_c = nn.Linear(2048, hidden)
        self.embed = nn.Embedding(vocab_size, embed, padding_idx=PAD)
        self.lstm = nn.LSTM(embed, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)

    def encode(self, img):
        with torch.no_grad():
            f = self.encoder(img).flatten(1)
        return torch.tanh(self.init_h(f)).unsqueeze(0), torch.tanh(self.init_c(f)).unsqueeze(0)

    def forward(self, img, caps):
        state = self.encode(img)
        out, _ = self.lstm(self.embed(caps[:, :-1]), state)
        return self.out(out)

@torch.no_grad()
def generate(model, img, vocab, max_len=60):
    """img: (1,3,H,W) tensor. Greedy decoding."""
    model.eval()
    state = model.encode(img)
    tok, ids = torch.tensor([[BOS]], device=img.device), []
    for _ in range(max_len):
        out, state = model.lstm(model.embed(tok), state)
        tok = model.out(out[:, -1]).argmax(-1, keepdim=True)
        if tok.item() == EOS:
            break
        ids.append(tok.item())
    return vocab.decode(ids)

def evaluate_bleu(model, ds, vocab, dev, n=200):
    scores = []
    for i in range(min(n, len(ds))):
        img, _, raw = ds[i]
        hyp = generate(model, img.unsqueeze(0).to(dev), vocab)
        scores.append(bleu4(" ".join(tokenize(raw)), hyp))
    return sum(scores) / max(len(scores), 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--val_csv", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default="report_model.pth")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = Vocab(pd.read_csv(a.csv)["report"].tolist())
    train_ds, val_ds = ReportDataset(a.csv, vocab, True), ReportDataset(a.val_csv, vocab)
    loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate, num_workers=2)
    model = ReportModel(len(vocab.itos)).to(dev)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)

    best = -1
    for ep in range(a.epochs):
        model.train()
        for imgs, caps, _ in loader:
            imgs, caps = imgs.to(dev), caps.to(dev)
            logits = model(imgs, caps)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), caps[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        b4 = evaluate_bleu(model, val_ds, vocab, dev)
        print(f"epoch {ep+1}: loss {loss.item():.3f}  val BLEU-4 {b4:.4f}")
        if b4 > best:
            best = b4
            torch.save({"model": model.state_dict(), "itos": vocab.itos}, a.out)

if __name__ == "__main__":
    main()
