"""
ImageNet-100 Long-Tail data loader
"""
import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Callable
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, Sampler
import torchvision.transforms as transforms
import numpy as np


class ImageNetLongTail(Dataset):
    """
    ImageNet-100 Long-Tail Dataset

    Directory structure expected:
    imagenet_root/
        train/
            n01440764/  # class synset
                image1.JPEG
                image2.JPEG
                ...
        val/
            n01440764/
                ...
    """

    def __init__(
        self,
        root: str,
        class_list: Dict[str, List[str]],
        split: str = "train",
        transform: Optional[Callable] = None,
        max_samples_per_class: Optional[Dict[str, int]] = None
    ):
        """
        Args:
            root: Path to ImageNet directory
            class_list: Dict with 'head', 'medium', 'tail' class lists
            split: 'train' or 'val'
            transform: Optional transform to apply
            max_samples_per_class: Optional dict to limit samples per class tier
                                  e.g., {'head': 1000, 'medium': 500, 'tail': 50}
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform

        # Combine all classes
        self.classes = sorted(
            class_list["head"] + class_list["medium"] + class_list["tail"]
        )
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        # Track which tier each class belongs to
        self.class_to_tier = {}
        for cls in class_list["head"]:
            self.class_to_tier[cls] = "head"
        for cls in class_list["medium"]:
            self.class_to_tier[cls] = "medium"
        for cls in class_list["tail"]:
            self.class_to_tier[cls] = "tail"

        # Load samples
        self.samples = self._load_samples(max_samples_per_class)

        print(f"Loaded {len(self.samples)} samples from {len(self.classes)} classes ({split} split)")
        self._print_statistics()

    def _load_samples(self, max_samples_per_class: Optional[Dict[str, int]] = None) -> List[tuple]:
        """Load image paths and labels"""
        samples = []
        split_dir = self.root / self.split

        if not split_dir.exists():
            raise RuntimeError(f"Split directory not found: {split_dir}")

        for class_name in self.classes:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                print(f"Warning: Class directory not found: {class_dir}")
                continue

            # Get all JPEG files
            image_files = sorted(list(class_dir.glob("*.JPEG")))

            # Apply sampling limit if specified
            if max_samples_per_class is not None:
                tier = self.class_to_tier[class_name]
                max_samples = max_samples_per_class.get(tier, len(image_files))
                image_files = image_files[:max_samples]

            # Add to samples
            class_idx = self.class_to_idx[class_name]
            for img_path in image_files:
                samples.append((str(img_path), class_idx))

        return samples

    def _print_statistics(self):
        """Print dataset statistics"""
        class_counts = {cls: 0 for cls in self.classes}
        for _, label in self.samples:
            class_name = self.classes[label]
            class_counts[class_name] += 1

        tier_counts = {"head": 0, "medium": 0, "tail": 0}
        tier_samples = {"head": 0, "medium": 0, "tail": 0}

        for cls, count in class_counts.items():
            tier = self.class_to_tier[cls]
            tier_counts[tier] += 1
            tier_samples[tier] += count

        print(f"\nDataset Statistics ({self.split}):")
        print(f"  Head classes: {tier_counts['head']} ({tier_samples['head']} samples, avg {tier_samples['head']/max(tier_counts['head'],1):.0f} per class)")
        print(f"  Medium classes: {tier_counts['medium']} ({tier_samples['medium']} samples, avg {tier_samples['medium']/max(tier_counts['medium'],1):.0f} per class)")
        print(f"  Tail classes: {tier_counts['tail']} ({tier_samples['tail']} samples, avg {tier_samples['tail']/max(tier_counts['tail'],1):.0f} per class)")
        print(f"  Total: {len(self.samples)} samples\n")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load image
        img = Image.open(img_path).convert('RGB')

        # Apply transform
        if self.transform is not None:
            img = self.transform(img)

        return img, label

    def get_class_weights(self) -> torch.Tensor:
        """Compute class weights for imbalanced learning (inverse frequency)"""
        class_counts = torch.zeros(len(self.classes))
        for _, label in self.samples:
            class_counts[label] += 1

        # Inverse frequency weighting
        weights = 1.0 / (class_counts + 1e-8)
        weights = weights / weights.sum() * len(self.classes)
        return weights


def get_transforms(split: str = "train", image_size: int = 224):
    """Get standard ImageNet transforms"""
    if split == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
        ])


class BalancedSampler(Sampler):
    """Balanced sampling across classes (useful for long-tail)"""

    def __init__(self, dataset: ImageNetLongTail, num_samples: Optional[int] = None):
        self.dataset = dataset
        self.num_samples = num_samples or len(dataset)

        # Group indices by class
        self.class_indices = [[] for _ in range(len(dataset.classes))]
        for idx, (_, label) in enumerate(dataset.samples):
            self.class_indices[label].append(idx)

    def __iter__(self):
        # Sample uniformly from each class
        indices = []
        num_classes = len(self.class_indices)

        for _ in range(self.num_samples):
            # Random class
            class_idx = torch.randint(0, num_classes, (1,)).item()
            # Random sample from that class
            sample_idx = torch.randint(0, len(self.class_indices[class_idx]), (1,)).item()
            indices.append(self.class_indices[class_idx][sample_idx])

        return iter(indices)

    def __len__(self):
        return self.num_samples


def build_dataloader(
    root: str,
    class_list_path: str,
    split: str = "train",
    batch_size: int = 256,
    num_workers: int = 4,
    image_size: int = 224,
    use_balanced_sampler: bool = False,
    max_samples_per_class: Optional[Dict[str, int]] = None
) -> DataLoader:
    """
    Build ImageNet-100 Long-Tail DataLoader

    Args:
        root: Path to ImageNet directory
        class_list_path: Path to class list JSON
        split: 'train' or 'val'
        batch_size: Batch size
        num_workers: Number of data loading workers
        image_size: Image size for transforms
        use_balanced_sampler: Whether to use balanced sampling
        max_samples_per_class: Optional sampling limits per tier
    """
    # Load class list
    with open(class_list_path, 'r') as f:
        class_list = json.load(f)

    # Create dataset
    transform = get_transforms(split, image_size)
    dataset = ImageNetLongTail(
        root=root,
        class_list=class_list,
        split=split,
        transform=transform,
        max_samples_per_class=max_samples_per_class
    )

    # Create sampler
    sampler = None
    shuffle = (split == "train")

    if use_balanced_sampler and split == "train":
        sampler = BalancedSampler(dataset, num_samples=len(dataset))
        shuffle = False  # Sampler handles shuffling

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train")
    )

    return dataloader


if __name__ == "__main__":
    # Test dataloader
    from class_selection import create_longtail_imagenet100, save_class_list

    # Create class list
    class_dict = create_longtail_imagenet100()
    save_class_list(class_dict, "./config/imagenet100_classes.json")

    # Test loading
    dataloader = build_dataloader(
        root="/path/to/imagenet",
        class_list_path="./config/imagenet100_classes.json",
        split="train",
        batch_size=32,
        num_workers=4
    )

    print(f"Created dataloader with {len(dataloader)} batches")

    # Test one batch
    for images, labels in dataloader:
        print(f"Batch shape: {images.shape}, Labels: {labels.shape}")
        break
