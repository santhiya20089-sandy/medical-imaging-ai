import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from config import LABELS, IMG_SIZE

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def get_transform(train=False):
    aug = [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)] if train else []
    return transforms.Compose(
        [transforms.Resize((IMG_SIZE, IMG_SIZE))] + aug
        + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )

def load_image(path_or_file):
    """Load PNG/JPG/DICOM (path or file-like) as RGB PIL image."""
    name = str(getattr(path_or_file, "name", path_or_file)).lower()
    if name.endswith((".dcm", ".dicom")):
        import pydicom
        ds = pydicom.dcmread(path_or_file)
        arr = ds.pixel_array.astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    return Image.open(path_or_file).convert("RGB")

class ChestXrayDataset(Dataset):
    def __init__(self, csv_path, train=False):
        self.df = pd.read_csv(csv_path)
        self.tf = get_transform(train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = self.tf(load_image(row["image_path"]))
        y = torch.tensor(row[LABELS].values.astype("float32"))
        return img, y
