"""
Weak supervision data pipeline:
1. Red Mini-ImageNet (controlled noisy labels)
2. CLIP-based pseudo-labeling for web images
"""
import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset
import torchvision.transforms as transforms

# CLIP for pseudo-labeling
import open_clip


class RedMiniImageNetDataset(Dataset):
    """
    Red Mini-ImageNet dataset with controlled noisy labels
    From: https://google.github.io/controlled-noisy-web-labels/
    """

    def __init__(
        self,
        root: str,
        noise_ratio: float = 0.25,
        transform: Optional[nn.Module] = None,
        download: bool = False
    ):
        """
        Args:
            root: Root directory for Red Mini-ImageNet
            noise_ratio: Noise ratio to use (0.0, 0.2, 0.4, 0.6, 0.8)
            transform: Image transform
            download: Whether to download dataset (requires manual setup)
        """
        self.root = Path(root)
        self.noise_ratio = noise_ratio
        self.transform = transform

        if download:
            print("Red Mini-ImageNet requires manual download.")
            print("1. Download from: https://google.github.io/controlled-noisy-web-labels/")
            print("2. Or use TensorFlow Datasets: controlled_noisy_web_labels/mini_imagenet_red")
            raise NotImplementedError("Please download manually")

        self.samples = self._load_samples()

    def _load_samples(self) -> List[Tuple[str, int, int]]:
        """
        Load samples with noisy labels

        Returns:
            List of (image_path, noisy_label, clean_label) tuples
        """
        samples = []
        # TODO: Implement loading from Red Mini-ImageNet format
        # This depends on how you download and structure the data
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, noisy_label, clean_label = self.samples[idx]

        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)

        # Return noisy label for training, clean label for analysis
        return img, noisy_label, clean_label


class CLIPPseudoLabeler:
    """Generate pseudo-labels using CLIP"""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str = "cuda"
    ):
        """
        Args:
            model_name: CLIP model architecture
            pretrained: Pretrained weights
            device: Device to run on
        """
        self.device = device

        # Load CLIP model
        print(f"Loading CLIP model: {model_name}")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained
        )
        self.model = self.model.to(device)
        self.model.eval()

        self.tokenizer = open_clip.get_tokenizer(model_name)

    def create_text_embeddings(self, class_names: List[str]) -> torch.Tensor:
        """
        Create text embeddings for class names

        Args:
            class_names: List of class names

        Returns:
            Text embeddings tensor (num_classes, embed_dim)
        """
        # Create prompts
        prompts = [f"a photo of a {name}" for name in class_names]

        # Tokenize
        text_tokens = self.tokenizer(prompts).to(self.device)

        # Encode
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features

    def label_images(
        self,
        image_paths: List[str],
        class_names: List[str],
        batch_size: int = 32,
        confidence_threshold: float = 0.3
    ) -> List[Tuple[int, float]]:
        """
        Generate pseudo-labels for images

        Args:
            image_paths: List of image paths
            class_names: List of class names
            batch_size: Batch size for processing
            confidence_threshold: Minimum confidence for labeling

        Returns:
            List of (predicted_class, confidence) tuples
            Returns (-1, 0.0) for low-confidence predictions
        """
        # Create text embeddings
        text_features = self.create_text_embeddings(class_names)

        results = []

        for i in tqdm(range(0, len(image_paths), batch_size), desc="CLIP labeling"):
            batch_paths = image_paths[i:i + batch_size]

            # Load and preprocess images
            images = []
            for path in batch_paths:
                try:
                    img = Image.open(path).convert('RGB')
                    img = self.preprocess(img)
                    images.append(img)
                except Exception as e:
                    print(f"Error loading {path}: {e}")
                    results.append((-1, 0.0))
                    continue

            if not images:
                continue

            images = torch.stack(images).to(self.device)

            # Encode images
            with torch.no_grad():
                image_features = self.model.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                # Compute similarities
                similarities = (image_features @ text_features.T).softmax(dim=-1)

                # Get predictions
                confidences, predictions = similarities.max(dim=-1)

            # Filter by confidence
            for pred, conf in zip(predictions.cpu().numpy(), confidences.cpu().numpy()):
                if conf >= confidence_threshold:
                    results.append((int(pred), float(conf)))
                else:
                    results.append((-1, 0.0))

        return results


def create_noisy_labels(
    clean_labels: np.ndarray,
    noise_ratio: float,
    num_classes: int,
    noise_type: str = "symmetric"
) -> np.ndarray:
    """
    Create synthetic noisy labels

    Args:
        clean_labels: Array of clean labels
        noise_ratio: Fraction of labels to corrupt (0.0 to 1.0)
        num_classes: Number of classes
        noise_type: 'symmetric' or 'asymmetric'

    Returns:
        Array of noisy labels
    """
    n = len(clean_labels)
    noisy_labels = clean_labels.copy()

    # Randomly select samples to corrupt
    num_corrupt = int(noise_ratio * n)
    corrupt_indices = np.random.choice(n, num_corrupt, replace=False)

    if noise_type == "symmetric":
        # Randomly flip to any other class
        for idx in corrupt_indices:
            true_label = clean_labels[idx]
            # Choose a different random class
            available_classes = [c for c in range(num_classes) if c != true_label]
            noisy_labels[idx] = np.random.choice(available_classes)

    elif noise_type == "asymmetric":
        # Flip to similar class (for ImageNet: within same superclass)
        # This is more realistic but requires class similarity knowledge
        for idx in corrupt_indices:
            true_label = clean_labels[idx]
            # Simple asymmetric: flip to (label + 1) % num_classes
            noisy_labels[idx] = (true_label + 1) % num_classes

    return noisy_labels


class WeakSupervisionDataset(Dataset):
    """Combined weak supervision dataset with confidence scores"""

    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        confidences: Optional[List[float]] = None,
        transform: Optional[nn.Module] = None
    ):
        """
        Args:
            image_paths: List of image file paths
            labels: List of (possibly noisy) labels
            confidences: Optional confidence scores for each label
            transform: Image transform
        """
        self.image_paths = image_paths
        self.labels = labels
        self.confidences = confidences if confidences is not None else [1.0] * len(labels)
        self.transform = transform

        # Filter out rejected samples (label = -1)
        valid_indices = [i for i, label in enumerate(labels) if label >= 0]
        self.image_paths = [self.image_paths[i] for i in valid_indices]
        self.labels = [self.labels[i] for i in valid_indices]
        self.confidences = [self.confidences[i] for i in valid_indices]

        print(f"Weak supervision dataset: {len(self)} samples")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        confidence = self.confidences[idx]

        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)

        return img, label, confidence


def prepare_weak_supervision_data(
    class_list: Dict[str, List[str]],
    output_dir: str,
    method: str = "red_miniimagenet",
    noise_ratio: float = 0.25,
    class_names: Optional[Dict[str, str]] = None
):
    """
    Prepare weak supervision dataset

    Args:
        class_list: Dictionary with 'head', 'medium', 'tail' class lists
        output_dir: Output directory
        method: 'red_miniimagenet' or 'clip_web'
        noise_ratio: Target noise ratio
        class_names: Mapping from synset to readable names (for CLIP)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if method == "red_miniimagenet":
        print(f"Setting up Red Mini-ImageNet with {noise_ratio*100}% noise")
        print("This requires manual download from:")
        print("https://google.github.io/controlled-noisy-web-labels/")
        print("\nAlternatively, use TensorFlow Datasets:")
        print("  pip install tensorflow-datasets")
        print("  import tensorflow_datasets as tfds")
        print("  ds = tfds.load('controlled_noisy_web_labels/mini_imagenet_red')")

    elif method == "clip_web":
        if class_names is None:
            raise ValueError("class_names required for CLIP method")

        print("CLIP-based pseudo-labeling requires web-scraped images")
        print("Steps:")
        print("1. Collect images from web (e.g., using google-images-download)")
        print("2. Run CLIP pseudo-labeling")
        print("3. Filter by confidence threshold")

        # Example CLIP labeling
        # labeler = CLIPPseudoLabeler()
        # all_classes = class_list["head"] + class_list["medium"] + class_list["tail"]
        # class_name_list = [class_names[synset] for synset in all_classes]
        # results = labeler.label_images(image_paths, class_name_list)

    else:
        raise ValueError(f"Unknown method: {method}")


if __name__ == "__main__":
    # Example: Create synthetic noisy labels for testing
    num_samples = 1000
    num_classes = 100
    clean_labels = np.random.randint(0, num_classes, num_samples)

    noisy_labels = create_noisy_labels(clean_labels, noise_ratio=0.25, num_classes=num_classes)

    print(f"Created {num_samples} samples with 25% label noise")
    print(f"Noise rate: {(clean_labels != noisy_labels).mean():.2%}")
