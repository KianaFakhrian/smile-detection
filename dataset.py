
"""
dataset.py — PyTorch Dataset for cropped GENKI-4K faces.

Reads:
    filename smile yaw pitch roll

Provides:
    SmileDataset
    get_dataloaders

Split:
    80% Train
    10% Validation
    10% Test
"""

import os
import random
from typing import Optional, Tuple, List, Dict

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ============================================================
# DEFAULT PATHS
# ============================================================

DEFAULT_CROPPED_DIR = "cropped"
DEFAULT_LABELS_FILE = "cropped_labels.txt"

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


# ============================================================
# IMAGENET NORMALIZATION
# ============================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# TRANSFORMS
# ============================================================

def get_transforms(
    image_size: int = 128,
    train: bool = True
) -> transforms.Compose:

    if train:

        return transforms.Compose([

            transforms.Resize((image_size, image_size)),

            # Horizontal flip
            transforms.RandomHorizontalFlip(p=0.5),

            # Small geometric changes
            transforms.RandomAffine(
                degrees=5,
                translate=(0.03, 0.03),
                scale=(0.95, 1.05),
            ),

            # Small color changes
            transforms.ColorJitter(
                brightness=0.12,
                contrast=0.12,
                saturation=0.05,
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),

        ])

    else:

        return transforms.Compose([

            transforms.Resize((image_size, image_size)),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),

        ])


# ============================================================
# DATASET
# ============================================================

class SmileDataset(Dataset):

    def __init__(
        self,
        image_dir: str,
        labels_file: str,
        image_names: List[str],
        labels: List[int],
        transform: Optional[transforms.Compose] = None,
    ):

        assert len(image_names) == len(labels), \
            "images and labels length mismatch"

        self.image_dir = image_dir
        self.labels_file = labels_file
        self.image_names = image_names
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:

        return len(self.image_names)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:

        fname = self.image_names[idx]

        path = os.path.join(self.image_dir, fname)

        img = Image.open(path).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        label = int(self.labels[idx])

        return img, label


# ============================================================
# LOAD LABELS
# ============================================================

def load_labels(
    labels_file: str
) -> Tuple[List[str], List[int]]:

    names = []
    smiles = []

    with open(labels_file, "r") as f:

        for line in f:

            parts = line.strip().split()

            if len(parts) < 2:
                continue

            fname = parts[0]
            smile = int(parts[1])

            names.append(fname)
            smiles.append(smile)

    return names, smiles


# ============================================================
# STRATIFIED SPLIT
# ============================================================

def stratified_split(
    labels: List[int],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:

    rng = random.Random(seed)

    by_label: Dict[int, List[int]] = {}

    for i, y in enumerate(labels):

        by_label.setdefault(y, []).append(i)

    train_idx = []
    val_idx = []
    test_idx = []

    for y, idxs in by_label.items():

        idxs = idxs[:]

        rng.shuffle(idxs)

        n = len(idxs)

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_idx.extend(idxs[:n_train])

        val_idx.extend(
            idxs[n_train:n_train + n_val]
        )

        test_idx.extend(
            idxs[n_train + n_val:]
        )

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return train_idx, val_idx, test_idx


# ============================================================
# GET DATALOADERS
# ============================================================

def get_dataloaders(
    cropped_dir: str = DEFAULT_CROPPED_DIR,
    labels_file: str = DEFAULT_LABELS_FILE,
    image_size: int = 128,
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:

    # --------------------------------------------------------
    # Load labels
    # --------------------------------------------------------

    all_names, all_labels = load_labels(labels_file)

    print(
        f"[dataset] loaded {len(all_names)} "
        f"labelled images from {labels_file}"
    )

    # --------------------------------------------------------
    # Class distribution
    # --------------------------------------------------------

    pos = sum(all_labels)

    neg = len(all_labels) - pos

    print(
        f"[dataset] smile={pos} non-smile={neg} "
        f"(ratio {pos/max(len(all_labels), 1):.2%} / "
        f"{neg/max(len(all_labels), 1):.2%})"
    )

    # --------------------------------------------------------
    # Split dataset
    # --------------------------------------------------------

    tr_idx, va_idx, te_idx = stratified_split(
        all_labels,
        train_ratio=0.8,
        val_ratio=0.1,
        seed=seed,
    )

    def pick(idx_list):

        return (
            [all_names[i] for i in idx_list],
            [all_labels[i] for i in idx_list],
        )

    tr_names, tr_labels = pick(tr_idx)

    va_names, va_labels = pick(va_idx)

    te_names, te_labels = pick(te_idx)

    print(
        f"[dataset] split "
        f"train={len(tr_names)} "
        f"val={len(va_names)} "
        f"test={len(te_names)}"
    )

    # --------------------------------------------------------
    # Transforms
    # --------------------------------------------------------

    train_tf = get_transforms(
        image_size=image_size,
        train=True,
    )

    eval_tf = get_transforms(
        image_size=image_size,
        train=False,
    )

    # --------------------------------------------------------
    # Create datasets
    # --------------------------------------------------------

    train_ds = SmileDataset(
        cropped_dir,
        labels_file,
        tr_names,
        tr_labels,
        train_tf,
    )

    val_ds = SmileDataset(
        cropped_dir,
        labels_file,
        va_names,
        va_labels,
        eval_tf,
    )

    test_ds = SmileDataset(
        cropped_dir,
        labels_file,
        te_names,
        te_labels,
        eval_tf,
    )

    # --------------------------------------------------------
    # Create dataloaders
    # --------------------------------------------------------

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # --------------------------------------------------------
    # Split information
    # --------------------------------------------------------

    split_info = {

        "total": len(all_names),

        "train": len(tr_names),

        "val": len(va_names),

        "test": len(te_names),

        "smile_pos": pos,

        "smile_neg": neg,

        "image_size": image_size,

    }

    return (
        train_loader,
        val_loader,
        test_loader,
        split_info,
    )


# ============================================================
# SELF TEST
# ============================================================

if __name__ == "__main__":

    tl, vl, tel, info = get_dataloaders()

    xb, yb = next(iter(tl))

    print(f"batch image shape: {xb.shape}")

    print(f"batch image dtype: {xb.dtype}")

    print(f"batch labels: {yb[:16].tolist()}")

    print(f"split info: {info}")
