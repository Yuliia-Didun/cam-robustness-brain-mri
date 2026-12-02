from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import CLASS_NAMES, CLASS_TO_IDX, IMG_EXTENSIONS, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD, SEED


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def list_samples(root: Path) -> pd.DataFrame:
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    rows: List[Dict[str, object]] = []
    for class_name in CLASS_NAMES:
        class_dir = root / class_name
        if not class_dir.exists():
            continue
        for image_path in sorted(class_dir.iterdir(), key=lambda p: p.name):
            if image_path.suffix.lower() in IMG_EXTENSIONS:
                rows.append({"path": str(image_path), "label": CLASS_TO_IDX[class_name]})
    return pd.DataFrame(rows)


def make_transforms() -> Tuple[object, object]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


class MRIDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform: object | None = None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, int]:
        row = self.dataframe.iloc[item]
        image = Image.open(row["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = int(row["label"])
        return image, label


def split_data(df_trainval: pd.DataFrame, df_test: pd.DataFrame | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_train, df_val = train_test_split(
        df_trainval,
        test_size=0.15,
        stratify=df_trainval["label"],
        random_state=SEED,
    )

    df_train = df_train.reset_index(drop=True)
    df_val = df_val.reset_index(drop=True)
    if df_test is None:
        df_test = pd.DataFrame(columns=["path", "label"])
    else:
        df_test = df_test.reset_index(drop=True)
    return df_train, df_val, df_test
