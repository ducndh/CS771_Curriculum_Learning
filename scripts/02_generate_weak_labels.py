#!/usr/bin/env python3
"""
Generate weak labels for curriculum learning:
- N1: Synthetic noise (25% random label flips)
- N2: CLIP-based noise (realistic confusion, constrained to 100 classes)
"""

import argparse
import json
import random
from pathlib import Path
from tqdm import tqdm
import numpy as np
import torch
from PIL import Image


def load_class_mapping(selected_synsets_file):
    """Load the 100 selected classes and their names"""
    # Read selected synsets (format: synset\tclassname)
    selected_synsets = []
    synset_to_classname = {}

    with open(selected_synsets_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split('\t')
                if len(parts) >= 2:
                    synset = parts[0]
                    classname = parts[1]
                    selected_synsets.append(synset)
                    synset_to_classname[synset] = classname

    # Create mapping for our 100 classes
    synset_to_idx = {synset: idx for idx, synset in enumerate(selected_synsets)}

    return selected_synsets, synset_to_idx, synset_to_classname


def get_ground_truth_labels(data_dir, selected_synsets, synset_to_idx):
    """Get ground truth labels for all images"""
    data_dir = Path(data_dir)
    image_to_label = {}

    for synset_idx, synset in enumerate(selected_synsets):
        synset_dir = data_dir / synset
        if not synset_dir.exists():
            print(f"Warning: {synset_dir} does not exist")
            continue

        for img_path in synset_dir.glob('*.JPEG'):
            image_to_label[str(img_path.relative_to(data_dir))] = synset_idx

    return image_to_label


def split_dataset_balanced(image_to_label, clean_size, seed=42):
    """
    Split dataset into clean and weak subsets with class-balanced sampling

    Args:
        image_to_label: Dict mapping image paths to labels
        clean_size: Number of images to keep as clean (rest will be weak)
        seed: Random seed for reproducibility

    Returns:
        clean_images: Set of image paths for clean subset
        weak_images: Set of image paths for weak subset
    """
    rng = random.Random(seed)

    # Group images by class
    class_to_images = {}
    for img_path, label in image_to_label.items():
        if label not in class_to_images:
            class_to_images[label] = []
        class_to_images[label].append(img_path)

    num_classes = len(class_to_images)
    clean_per_class = clean_size // num_classes

    clean_images = set()
    weak_images = set()

    for label, images in class_to_images.items():
        # Shuffle images for this class
        class_images = list(images)
        rng.shuffle(class_images)

        # Split: first clean_per_class go to clean, rest to weak
        clean_images.update(class_images[:clean_per_class])
        weak_images.update(class_images[clean_per_class:])

    print(f"\nDataset split (class-balanced):")
    print(f"  Clean subset: {len(clean_images)} images ({clean_per_class} per class)")
    print(f"  Weak subset: {len(weak_images)} images")

    return clean_images, weak_images


def generate_N1_synthetic_noise(image_to_label, num_classes, noise_rate=0.25):
    """
    N1: Synthetic noise - randomly flip noise_rate% of labels

    Args:
        image_to_label: Dict mapping image paths to true labels
        num_classes: Number of classes (100)
        noise_rate: Fraction of labels to flip (default 0.25 = 25%)

    Returns:
        Dict mapping image paths to noisy labels
    """
    noisy_labels = {}
    num_flipped = 0

    for img_path, true_label in image_to_label.items():
        if random.random() < noise_rate:
            # Flip to a random wrong class
            wrong_classes = [c for c in range(num_classes) if c != true_label]
            noisy_label = random.choice(wrong_classes)
            num_flipped += 1
        else:
            noisy_label = true_label

        noisy_labels[img_path] = noisy_label

    print(f"N1 Synthetic Noise: Flipped {num_flipped}/{len(image_to_label)} labels ({100*num_flipped/len(image_to_label):.1f}%)")
    return noisy_labels


def generate_N2_clip_noise(image_to_label, data_dir, selected_synsets, synset_to_classname, batch_size=64, device='cuda'):
    """
    N2: CLIP-based noise - use CLIP to predict labels, constrained to 100 classes

    This creates realistic confusion (e.g., confusing similar dog breeds)
    but guarantees predictions are within our 100 selected classes.

    Args:
        image_to_label: Dict mapping image paths to true labels
        data_dir: Root directory of images
        selected_synsets: List of 100 selected synsets
        synset_to_classname: Dict mapping synsets to class names
        batch_size: Batch size for CLIP inference
        device: Device to run CLIP on

    Returns:
        Dict mapping image paths to CLIP-predicted labels
    """
    try:
        import clip
    except ImportError:
        print("ERROR: CLIP not installed. Install with: pip install git+https://github.com/openai/CLIP.git")
        return None

    print("Loading CLIP model...")
    model, preprocess = clip.load("ViT-B/32", device=device)

    # Prepare text prompts for all 100 classes
    # Format: "a photo of a {classname}"
    text_prompts = []
    for synset in selected_synsets:
        # Use the actual class name from mapping
        classname = synset_to_classname.get(synset, synset).replace('_', ' ')
        prompt = f"a photo of a {classname}"
        text_prompts.append(prompt)

    # Encode all text prompts
    print(f"Encoding {len(text_prompts)} class prompts...")
    with torch.no_grad():
        text_tokens = clip.tokenize(text_prompts).to(device)
        text_features = model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    # Process images in batches
    data_dir = Path(data_dir)
    clip_labels = {}
    num_correct = 0
    num_wrong = 0

    image_paths = list(image_to_label.keys())

    print(f"Processing {len(image_paths)} images with CLIP...")
    for i in tqdm(range(0, len(image_paths), batch_size)):
        batch_paths = image_paths[i:i+batch_size]
        batch_images = []

        # Load and preprocess images
        for rel_path in batch_paths:
            full_path = data_dir / rel_path
            try:
                img = Image.open(full_path).convert('RGB')
                img_tensor = preprocess(img)
                batch_images.append(img_tensor)
            except Exception as e:
                print(f"Error loading {full_path}: {e}")
                # Use true label as fallback
                clip_labels[rel_path] = image_to_label[rel_path]
                continue

        if not batch_images:
            continue

        # Encode images
        batch_tensor = torch.stack(batch_images).to(device)
        with torch.no_grad():
            image_features = model.encode_image(batch_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # Compute similarity with all 100 class prompts
            similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)

            # Get predicted class (argmax over 100 classes)
            predictions = similarity.argmax(dim=-1).cpu().numpy()

        # Store predictions
        for idx, rel_path in enumerate(batch_paths):
            if idx < len(predictions):
                clip_pred = int(predictions[idx])
                clip_labels[rel_path] = clip_pred

                # Track accuracy
                if clip_pred == image_to_label[rel_path]:
                    num_correct += 1
                else:
                    num_wrong += 1

    total = num_correct + num_wrong
    if total > 0:
        accuracy = 100.0 * num_correct / total
        noise_rate = 100.0 * num_wrong / total
        print(f"\nN2 CLIP Noise Statistics:")
        print(f"  Correct: {num_correct}/{total} ({accuracy:.1f}%)")
        print(f"  Wrong: {num_wrong}/{total} ({noise_rate:.1f}%)")
        print(f"  All predictions constrained to 100 selected classes ✓")

    return clip_labels


def save_weak_labels(labels, output_file, data_dir, selected_synsets):
    """Save weak labels in format: relative_path label"""
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        for img_path, label in sorted(labels.items()):
            f.write(f"{img_path} {label}\n")

    print(f"Saved {len(labels)} weak labels to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate weak labels (N1 and N2)")
    parser.add_argument('--data_dir', type=str, default='data/selected_100/train',
                        help='Directory containing the 100-class dataset')
    parser.add_argument('--selected_synsets', type=str, default='config/selected_100_synsets.txt',
                        help='File with 100 selected synsets (format: synset\\tclassname)')
    parser.add_argument('--output_dir', type=str, default='experiments/weak_supervision',
                        help='Output directory for weak labels')
    parser.add_argument('--noise_type', type=str, choices=['N1', 'N2', 'both'], default='both',
                        help='Which noise type to generate')
    parser.add_argument('--n1_noise_rate', type=float, default=0.25,
                        help='Noise rate for N1 (default: 0.25 = 25%)')
    parser.add_argument('--clip_batch_size', type=int, default=64,
                        help='Batch size for CLIP inference')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device for CLIP inference')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--weak_subset_size', type=int, default=None,
                        help='Number of images to use for weak labels (rest will be clean). If None, use all images.')

    args = parser.parse_args()

    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("="*60)
    print("Weak Label Generation")
    print("="*60)

    # Load class mapping
    print("\nLoading class mapping...")
    selected_synsets, synset_to_idx, synset_to_classname = load_class_mapping(
        args.selected_synsets
    )
    print(f"Loaded {len(selected_synsets)} classes")
    print(f"Example classes: {', '.join(list(synset_to_classname.values())[:5])}")

    # Get ground truth labels
    print("\nScanning dataset for ground truth labels...")
    image_to_label = get_ground_truth_labels(args.data_dir, selected_synsets, synset_to_idx)
    print(f"Found {len(image_to_label)} images")

    if len(image_to_label) == 0:
        print("ERROR: No images found!")
        return

    # Split dataset if weak_subset_size is specified
    if args.weak_subset_size is not None:
        print("\n" + "="*60)
        print("Splitting Dataset into Clean and Weak Subsets")
        print("="*60)
        clean_size = len(image_to_label) - args.weak_subset_size
        clean_images, weak_images = split_dataset_balanced(image_to_label, clean_size, seed=args.seed)

        # Save split information
        split_file = Path(args.output_dir) / 'dataset_split.txt'
        with open(split_file, 'w') as f:
            f.write(f"# Dataset split (seed={args.seed})\n")
            f.write(f"# Clean: {len(clean_images)} images\n")
            f.write(f"# Weak: {len(weak_images)} images\n\n")
            f.write("# Clean images (use for real dataset R):\n")
            for img in sorted(clean_images):
                f.write(f"clean {img}\n")
            f.write("\n# Weak images (use for weak labels N1/N2):\n")
            for img in sorted(weak_images):
                f.write(f"weak {img}\n")
        print(f"Saved dataset split to {split_file}")

        # Filter image_to_label to only include weak subset for label generation
        weak_image_to_label = {img: label for img, label in image_to_label.items() if img in weak_images}
        print(f"\nGenerating weak labels for {len(weak_image_to_label)} images (weak subset only)")
    else:
        weak_image_to_label = image_to_label
        print(f"\nGenerating weak labels for all {len(image_to_label)} images")

    # Generate N1 (synthetic noise)
    if args.noise_type in ['N1', 'both']:
        print("\n" + "="*60)
        print("Generating N1: Synthetic Noise")
        print("="*60)
        n1_labels = generate_N1_synthetic_noise(
            weak_image_to_label,
            num_classes=len(selected_synsets),
            noise_rate=args.n1_noise_rate
        )
        save_weak_labels(
            n1_labels,
            Path(args.output_dir) / 'N1_synthetic_noise.txt',
            args.data_dir,
            selected_synsets
        )

    # Generate N2 (CLIP-based noise)
    if args.noise_type in ['N2', 'both']:
        print("\n" + "="*60)
        print("Generating N2: CLIP-based Noise")
        print("="*60)
        n2_labels = generate_N2_clip_noise(
            weak_image_to_label,
            args.data_dir,
            selected_synsets,
            synset_to_classname,
            batch_size=args.clip_batch_size,
            device=args.device
        )
        if n2_labels is not None:
            save_weak_labels(
                n2_labels,
                Path(args.output_dir) / 'N2_clip_noise.txt',
                args.data_dir,
                selected_synsets
            )

    print("\n" + "="*60)
    print("Weak label generation complete!")
    print("="*60)
    print(f"\nOutput directory: {args.output_dir}")
    print("\nGenerated files:")
    if args.noise_type in ['N1', 'both']:
        print(f"  - N1_synthetic_noise.txt ({args.n1_noise_rate*100:.0f}% random flips)")
    if args.noise_type in ['N2', 'both']:
        print(f"  - N2_clip_noise.txt (CLIP predictions, constrained to 100 classes)")


if __name__ == '__main__':
    main()
