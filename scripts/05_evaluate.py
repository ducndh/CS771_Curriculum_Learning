#!/usr/bin/env python3
"""
Evaluate trained models on ImageNet-1000 test set (filtered to selected 100 classes)

Usage:
    python scripts/evaluate_on_test_set.py --checkpoint path/to/model.pth --test_dir /path/to/imagenet/val
"""

import os
import argparse
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import numpy as np

def load_class_mapping(config_path='config/selected_100_classes.json'):
    """Load the mapping of our 100 selected classes to ImageNet-1000 indices."""
    with open(config_path, 'r') as f:
        class_info = json.load(f)

    # Create mapping: ImageNet1000_idx -> our_class_idx
    imagenet_to_ours = {}
    for our_idx, (class_name, info) in enumerate(class_info.items()):
        imagenet_idx = info.get('imagenet_idx') or info.get('class_idx')
        if imagenet_idx is not None:
            imagenet_to_ours[imagenet_idx] = our_idx

    return imagenet_to_ours, class_info

def filter_imagenet_dataset(imagenet_val_dir, selected_classes_mapping):
    """
    Create a filtered dataset containing only the 100 selected classes.

    Args:
        imagenet_val_dir: Path to ImageNet validation set
        selected_classes_mapping: Dict mapping ImageNet-1000 idx to our 100-class idx

    Returns:
        Filtered dataset
    """
    # ImageNet validation transform (same as training)
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    # Load full ImageNet validation set
    full_dataset = datasets.ImageFolder(imagenet_val_dir, transform=transform)

    # Filter to our 100 classes
    filtered_samples = []
    for img_path, original_class in full_dataset.samples:
        if original_class in selected_classes_mapping:
            new_class = selected_classes_mapping[original_class]
            filtered_samples.append((img_path, new_class))

    # Create new dataset with filtered samples
    class FilteredImageNet(torch.utils.data.Dataset):
        def __init__(self, samples, transform):
            self.samples = samples
            self.transform = transform
            self.loader = datasets.folder.default_loader

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            path, target = self.samples[idx]
            sample = self.loader(path)
            if self.transform:
                sample = self.transform(sample)
            return sample, target

    filtered_dataset = FilteredImageNet(filtered_samples, transform)

    print(f"Filtered ImageNet-1000 validation set:")
    print(f"  Total images: {len(filtered_dataset)}")
    print(f"  Classes: 100 (from original 1000)")
    print(f"  Avg images/class: {len(filtered_dataset) / 100:.1f}")

    return filtered_dataset

def load_model(checkpoint_path, num_classes=100):
    """Load trained model from checkpoint."""
    import sys
    from pathlib import Path
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))

    from models.resnet import ResNet18WithAuxBN

    model = ResNet18WithAuxBN(num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)

    return model

@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evaluate model on test set."""
    model.eval()
    model.to(device)

    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for images, labels in tqdm(dataloader, desc="Evaluating"):
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    accuracy = 100 * correct / total

    return {
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels)
    }

def per_class_accuracy(predictions, labels, num_classes=100):
    """Calculate per-class accuracy."""
    per_class_correct = np.zeros(num_classes)
    per_class_total = np.zeros(num_classes)

    for pred, label in zip(predictions, labels):
        per_class_total[label] += 1
        if pred == label:
            per_class_correct[label] += 1

    per_class_acc = per_class_correct / (per_class_total + 1e-10) * 100

    return per_class_acc, per_class_correct, per_class_total

def main():
    parser = argparse.ArgumentParser(description='Evaluate model on ImageNet test set')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--test_dir', type=str,
                       default='/path/to/imagenet/val',
                       help='Path to ImageNet validation directory')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use for evaluation')
    parser.add_argument('--output', type=str, default='test_results.json',
                       help='Output file for results')

    args = parser.parse_args()

    print("="*80)
    print("IMAGENET TEST SET EVALUATION")
    print("="*80)

    # Load class mapping
    print("\n1. Loading class mapping...")
    imagenet_to_ours, class_info = load_class_mapping()
    print(f"   Loaded mapping for {len(imagenet_to_ours)} classes")

    # Filter ImageNet dataset
    print("\n2. Filtering ImageNet validation set...")
    test_dataset = filter_imagenet_dataset(args.test_dir, imagenet_to_ours)

    # Create dataloader
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # Load model
    print(f"\n3. Loading model from {args.checkpoint}...")
    model = load_model(args.checkpoint)
    print(f"   Model loaded successfully")

    # Evaluate
    print(f"\n4. Evaluating on {len(test_dataset)} test images...")
    results = evaluate(model, test_loader, args.device)

    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    print(f"\nOverall Test Accuracy: {results['accuracy']:.2f}%")
    print(f"Correct: {results['correct']} / {results['total']}")

    # Per-class accuracy
    print("\n5. Computing per-class accuracy...")
    per_class_acc, per_class_correct, per_class_total = per_class_accuracy(
        results['predictions'], results['labels']
    )

    # Summary statistics
    print(f"\nPer-class accuracy statistics:")
    print(f"  Mean: {np.mean(per_class_acc):.2f}%")
    print(f"  Std:  {np.std(per_class_acc):.2f}%")
    print(f"  Min:  {np.min(per_class_acc):.2f}%")
    print(f"  Max:  {np.max(per_class_acc):.2f}%")

    # Find best and worst classes
    best_classes = np.argsort(per_class_acc)[-5:][::-1]
    worst_classes = np.argsort(per_class_acc)[:5]

    print("\nTop 5 classes:")
    for idx in best_classes:
        print(f"  Class {idx}: {per_class_acc[idx]:.2f}% ({int(per_class_correct[idx])}/{int(per_class_total[idx])})")

    print("\nWorst 5 classes:")
    for idx in worst_classes:
        print(f"  Class {idx}: {per_class_acc[idx]:.2f}% ({int(per_class_correct[idx])}/{int(per_class_total[idx])})")

    # Save results
    output_data = {
        'checkpoint': args.checkpoint,
        'test_accuracy': results['accuracy'],
        'total_correct': int(results['correct']),
        'total_samples': int(results['total']),
        'per_class_accuracy': per_class_acc.tolist(),
        'per_class_correct': per_class_correct.tolist(),
        'per_class_total': per_class_total.tolist(),
        'statistics': {
            'mean': float(np.mean(per_class_acc)),
            'std': float(np.std(per_class_acc)),
            'min': float(np.min(per_class_acc)),
            'max': float(np.max(per_class_acc))
        }
    }

    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n✓ Results saved to {args.output}")

if __name__ == '__main__':
    main()
