#!/usr/bin/env python3
"""
Per-class validation accuracy evaluation for bias correlation analysis

Computes accuracy for each of the 100 classes separately.
This will be used to correlate with CLIP N2 per-class accuracy.
"""
import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.resnet import ResNet18WithAuxBN


def load_model(checkpoint_path, num_classes=100):
    """Load trained model from checkpoint."""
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
def evaluate_per_class(model, dataloader, device, class_to_idx):
    """Evaluate model and compute per-class accuracy."""
    model.eval()
    model.to(device)

    # Track correct and total per class
    class_correct = defaultdict(int)
    class_total = defaultdict(int)

    for images, labels in tqdm(dataloader, desc="Evaluating"):
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        # Update per-class stats
        for label, pred in zip(labels, predicted):
            label_item = label.item()
            class_total[label_item] += 1
            if pred == label:
                class_correct[label_item] += 1

    # Compute per-class accuracy
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    per_class_acc = {}

    for class_idx in range(len(class_to_idx)):
        if class_total[class_idx] > 0:
            acc = 100.0 * class_correct[class_idx] / class_total[class_idx]
            class_name = idx_to_class[class_idx]
            per_class_acc[class_name] = {
                'accuracy': acc,
                'correct': class_correct[class_idx],
                'total': class_total[class_idx]
            }
        else:
            class_name = idx_to_class[class_idx]
            per_class_acc[class_name] = {
                'accuracy': 0.0,
                'correct': 0,
                'total': 0
            }

    # Overall accuracy
    total_correct = sum(class_correct.values())
    total_samples = sum(class_total.values())
    overall_acc = 100.0 * total_correct / total_samples if total_samples > 0 else 0.0

    return per_class_acc, overall_acc


def main():
    parser = argparse.ArgumentParser(description='Evaluate per-class validation accuracy')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--strategy', type=str, required=True,
                        help='Strategy name (e.g., B5, C2, C6)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON file (default: results/{strategy}_per_class.json)')
    parser.add_argument('--val_dir', type=str, default='data/selected_100/val',
                        help='Validation set directory')
    parser.add_argument('--gpu', type=int, default=None,
                        help='GPU to use (default: auto-select)')
    args = parser.parse_args()

    print("=" * 80)
    print(f"PER-CLASS EVALUATION: {args.strategy}")
    print("=" * 80)

    # Device
    if args.gpu is not None:
        device = torch.device(f'cuda:{args.gpu}')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Load validation set
    print(f"\nLoading validation set from: {args.val_dir}")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    val_dataset = datasets.ImageFolder(args.val_dir, transform=transform)
    val_loader = DataLoader(
        val_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"Validation set size: {len(val_dataset)} images")
    print(f"Number of classes: {len(val_dataset.classes)}")

    # Load model
    print(f"\nLoading checkpoint: {args.checkpoint}")
    if not Path(args.checkpoint).exists():
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        return

    model = load_model(args.checkpoint)

    # Evaluate
    print("\nEvaluating...")
    per_class_acc, overall_acc = evaluate_per_class(
        model, val_loader, device, val_dataset.class_to_idx
    )

    print(f"\n✓ Overall Validation Accuracy: {overall_acc:.2f}%")

    # Prepare results
    results = {
        'strategy': args.strategy,
        'checkpoint': args.checkpoint,
        'overall_accuracy': overall_acc,
        'per_class_accuracy': per_class_acc,
        'num_classes': len(per_class_acc),
        'total_samples': len(val_dataset)
    }

    # Save results
    if args.output is None:
        output_dir = Path('results/per_class_evaluation')
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"{args.strategy}_per_class.json"
    else:
        output_file = Path(args.output)
        output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to: {output_file}")

    # Print some statistics
    accuracies = [data['accuracy'] for data in per_class_acc.values()]
    import numpy as np

    print("\nPer-class accuracy statistics:")
    print(f"  Mean:   {np.mean(accuracies):.2f}%")
    print(f"  Std:    {np.std(accuracies):.2f}%")
    print(f"  Min:    {np.min(accuracies):.2f}%")
    print(f"  Max:    {np.max(accuracies):.2f}%")

    # Show worst performing classes
    print("\nWorst 5 classes:")
    sorted_classes = sorted(per_class_acc.items(), key=lambda x: x[1]['accuracy'])
    for class_name, data in sorted_classes[:5]:
        print(f"  {class_name}: {data['accuracy']:.2f}% ({data['correct']}/{data['total']})")

    # Show best performing classes
    print("\nBest 5 classes:")
    for class_name, data in sorted_classes[-5:][::-1]:
        print(f"  {class_name}: {data['accuracy']:.2f}% ({data['correct']}/{data['total']})")


if __name__ == '__main__':
    main()
