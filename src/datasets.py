"""
datasets.py — Data loaders for CIFAR-10, CIFAR-10-C, and SVHN.

CIFAR-10:   Train (45k) / Val (5k) / Test (10k)
CIFAR-10-C: 19 corruption types × 5 severities (downloaded separately)
SVHN:       Test split only (used as OOD)
"""

import os
import numpy as np

import torch
from torch.utils.data import DataLoader, Subset, Dataset, random_split
import torchvision
import torchvision.transforms as T


# ------------------------------------------------------------------ #
#  Standard CIFAR-10 transforms
# ------------------------------------------------------------------ #

def get_cifar10_transforms(mean, std):
    """Return (train_transform, test_transform) for CIFAR-10."""
    train_transform = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    test_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train_transform, test_transform


# ------------------------------------------------------------------ #
#  CIFAR-10 loaders
# ------------------------------------------------------------------ #

def get_cifar10_loaders(data_dir: str,
                        batch_size: int,
                        val_split: int = 5000,
                        num_workers: int = 4,
                        pin_memory: bool = True,
                        mean=(0.4914, 0.4822, 0.4465),
                        std=(0.2470, 0.2435, 0.2616),
                        seed: int = 42):
    """
    Returns train_loader, val_loader, test_loader for CIFAR-10.
    
    Carves `val_split` images from the 50k training set for validation.
    """
    train_transform, test_transform = get_cifar10_transforms(mean, std)

    # Full training set with training augmentation
    full_train = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    # Same training images but with test transform (for validation)
    full_train_eval = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=test_transform
    )

    # Split into train / val with fixed seed
    num_train = len(full_train) - val_split
    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(
        range(len(full_train)), [num_train, val_split], generator=generator
    )
    # Convert to plain lists of indices
    train_indices = list(train_indices)
    val_indices = list(val_indices)

    train_set = Subset(full_train, train_indices)            # augmented
    val_set   = Subset(full_train_eval, val_indices)         # no augmentation

    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )

    print(f"[data] CIFAR-10  train={len(train_set)}  val={len(val_set)}  test={len(test_set)}")
    return train_loader, val_loader, test_loader


# ------------------------------------------------------------------ #
#  CIFAR-10-C loader
# ------------------------------------------------------------------ #

# The 19 corruption types in CIFAR-10-C
CIFAR10C_CORRUPTIONS = [
    "brightness", "contrast", "defocus_blur", "elastic_transform",
    "fog", "frost", "gaussian_blur", "gaussian_noise",
    "glass_blur", "impulse_noise", "jpeg_compression",
    "motion_blur", "pixelate", "saturate", "shot_noise",
    "snow", "spatter", "speckle_noise", "zoom_blur",
]


class CIFAR10C(Dataset):
    """
    CIFAR-10-C dataset (Hendrycks & Dietterich).
    
    Expects the .npy files to be in `root/CIFAR-10-C/`:
        - <corruption>.npy   (shape: [50000, 32, 32, 3], uint8)
        - labels.npy         (shape: [50000], int)
    
    Each .npy file contains 10,000 images per severity level,
    concatenated: indices 0-9999 = severity 1, 10000-19999 = severity 2, etc.
    """

    def __init__(self, root: str, corruption: str, severity: int,
                 transform=None):
        assert corruption in CIFAR10C_CORRUPTIONS, \
            f"Unknown corruption '{corruption}'. Choose from: {CIFAR10C_CORRUPTIONS}"
        assert 1 <= severity <= 5, "Severity must be 1-5."

        c10c_dir = os.path.join(root, "CIFAR-10-C")
        images_all = np.load(os.path.join(c10c_dir, f"{corruption}.npy"))
        labels_all = np.load(os.path.join(c10c_dir, "labels.npy"))

        # Extract the 10k slice for the requested severity
        start = (severity - 1) * 10_000
        end   = severity * 10_000
        self.images = images_all[start:end]   # (10000, 32, 32, 3) uint8
        self.labels = labels_all[start:end].astype(np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]                # numpy HWC uint8
        label = int(self.labels[idx])

        # Convert to PIL for compatibility with torchvision transforms
        from PIL import Image
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        return img, label


def get_cifar10c_loader(data_dir: str,
                        corruption: str,
                        severity: int,
                        batch_size: int,
                        num_workers: int = 4,
                        pin_memory: bool = True,
                        mean=(0.4914, 0.4822, 0.4465),
                        std=(0.2470, 0.2435, 0.2616)):
    """Return a DataLoader for one corruption type at one severity."""
    _, test_transform = get_cifar10_transforms(mean, std)

    dataset = CIFAR10C(data_dir, corruption, severity, transform=test_transform)

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    print(f"[data] CIFAR-10-C  corruption={corruption}  severity={severity}  n={len(dataset)}")
    return loader


# ------------------------------------------------------------------ #
#  SVHN loader (OOD)
# ------------------------------------------------------------------ #

def get_svhn_loader(data_dir: str,
                    batch_size: int,
                    num_workers: int = 4,
                    pin_memory: bool = True,
                    mean=(0.4914, 0.4822, 0.4465),
                    std=(0.2470, 0.2435, 0.2616)):
    """
    Return SVHN test-set loader.
    
    Uses the same normalization as CIFAR-10 so the model sees it
    in the same input space. This is standard for OOD evaluation.
    """
    _, test_transform = get_cifar10_transforms(mean, std)

    dataset = torchvision.datasets.SVHN(
        root=os.path.join(data_dir, "SVHN"),
        split="test",
        download=True,
        transform=test_transform,
    )

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    print(f"[data] SVHN (OOD)  n={len(dataset)}")
    return loader
