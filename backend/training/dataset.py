"""
dataset.py

PyTorch Dataset and DataLoader pipeline for Food Vision classification.
Supports standard directory structures (ImageFolder layout), custom image list,
and synthetic data generation for testing/verification without downloading datasets.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split


# -----------------------------------------------------------------------------
# Default ImageNet Normalization Constants
# -----------------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# -----------------------------------------------------------------------------
# Transforms Helpers
# -----------------------------------------------------------------------------
def get_train_transforms(image_size: int = 224):
    """
    Standard data augmentation pipeline for training food classification models.
    Uses torchvision transforms if available, otherwise returns None.
    """
    try:
        from torchvision import transforms

        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    except ImportError:
        return None


def get_val_transforms(image_size: int = 224):
    """
    Deterministic preprocessing pipeline for validation and inference.
    """
    try:
        from torchvision import transforms

        return transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    except ImportError:
        return None


# -----------------------------------------------------------------------------
# Synthetic Dataset for Smoke Tests & Verification
# -----------------------------------------------------------------------------
class SyntheticFoodDataset(Dataset):
    """
    In-memory synthetic dataset that generates random tensors and food class labels.
    Enables immediate testing of model architectures and training loops without
    requiring a local dataset download.
    """

    DEFAULT_CLASSES = [
        "apple", "banana", "salad", "grilled_salmon", "rice_bowl",
        "chicken_breast", "broccoli", "oatmeal", "avocado_toast", "yogurt"
    ]

    def __init__(
        self,
        num_samples: int = 200,
        num_classes: int = 10,
        image_size: int = 224,
        class_names: Optional[List[str]] = None,
    ):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.image_size = image_size
        self.class_names = (
            class_names if class_names is not None
            else self.DEFAULT_CLASSES[:num_classes]
        )

        # Pre-generate deterministic targets for reproducibility
        torch.manual_seed(42)
        self.targets = torch.randint(0, self.num_classes, (self.num_samples,))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        target = int(self.targets[idx])
        # Generate pseudo-random image tensor with slight class-conditioned shift
        base = torch.randn(3, self.image_size, self.image_size) * 0.2
        class_bias = (target / float(self.num_classes)) * 0.1
        image = torch.clamp(base + 0.5 + class_bias, 0.0, 1.0)
        return image, target


# -----------------------------------------------------------------------------
# File-based Dataset (ImageFolder Wrapper)
# -----------------------------------------------------------------------------
class FoodDataset(Dataset):
    """
    Dataset loader for food image classification.
    Expects directory structure:
        data_dir/
            class_a/
                img1.jpg
                img2.png
            class_b/
                img3.jpg
    """

    VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(
        self,
        root_dir: str | Path,
        transform: Optional[Callable] = None,
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []
        self.class_names: List[str] = []

        self._scan_directory()

    def _scan_directory(self) -> None:
        if not self.root_dir.exists():
            return

        class_dirs = [
            d for d in sorted(self.root_dir.iterdir())
            if d.is_dir() and not d.name.startswith(".")
        ]

        self.class_names = [d.name for d in class_dirs]
        class_to_idx = {name: i for i, name in enumerate(self.class_names)}

        for class_dir in class_dirs:
            label = class_to_idx[class_dir.name]
            for file_path in class_dir.iterdir():
                if file_path.suffix.lower() in self.VALID_EXTENSIONS:
                    self.samples.append((file_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        from PIL import Image

        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)
        else:
            try:
                from torchvision import transforms
                image = transforms.ToTensor()(image)
            except ImportError:
                import numpy as np
                arr = np.array(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
                image = torch.from_numpy(arr)

        return image, label


# -----------------------------------------------------------------------------
# DataLoader Factory
# -----------------------------------------------------------------------------
def get_data_loaders(
    data_dir: Optional[str | Path] = None,
    batch_size: int = 32,
    num_workers: int = 0,
    image_size: int = 224,
    val_split: float = 0.2,
    seed: int = 42,
    use_synthetic_fallback: bool = True,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    Builds training and validation DataLoaders.
    If data_dir is missing or contains no valid images, gracefully falls back
    to a synthetic dataset when use_synthetic_fallback is True.
    """
    train_transform = get_train_transforms(image_size)
    val_transform = get_val_transforms(image_size)

    dataset: Optional[Dataset] = None
    class_names: List[str] = []

    if data_dir is not None and Path(data_dir).exists():
        disk_dataset = FoodDataset(data_dir, transform=train_transform)
        if len(disk_dataset) > 0:
            dataset = disk_dataset
            class_names = disk_dataset.class_names

    if dataset is None:
        if not use_synthetic_fallback:
            raise ValueError(f"No valid images found in {data_dir} and synthetic fallback is disabled.")
        synthetic = SyntheticFoodDataset(num_samples=240, num_classes=10, image_size=image_size)
        dataset = synthetic
        class_names = synthetic.class_names

    # Split dataset into train and val
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, class_names
