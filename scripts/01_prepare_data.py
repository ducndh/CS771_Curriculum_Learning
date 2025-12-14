"""
Extract selected 100 classes from full ImageNet to data/selected_100/
"""
import json
import shutil
from pathlib import Path
from tqdm import tqdm

def main():
    # Load selected classes
    with open('config/selected_100_classes.json') as f:
        data = json.load(f)

    synsets = data['synsets']
    print(f"Extracting {len(synsets)} classes...")

    # Paths
    imagenet_root = Path('data/imagenet')
    output_root = Path('data/selected_100')

    # Create output directories
    (output_root / 'train').mkdir(parents=True, exist_ok=True)
    (output_root / 'val').mkdir(parents=True, exist_ok=True)

    # Extract train
    print("\nExtracting training data...")
    for synset in tqdm(synsets):
        src = imagenet_root / 'train' / synset
        dst = output_root / 'train' / synset

        if src.exists():
            if dst.exists():
                print(f"  {synset} already exists, skipping")
                continue
            shutil.copytree(src, dst)
        else:
            print(f"  Warning: {synset} not found in {src}")

    # Extract val
    print("\nExtracting validation data...")
    for synset in tqdm(synsets):
        src = imagenet_root / 'val' / synset
        dst = output_root / 'val' / synset

        if src.exists():
            if dst.exists():
                continue
            shutil.copytree(src, dst)

    # Count images
    train_count = sum(len(list((output_root / 'train' / s).glob('*.JPEG')))
                     for s in synsets if (output_root / 'train' / s).exists())
    val_count = sum(len(list((output_root / 'val' / s).glob('*.JPEG')))
                   for s in synsets if (output_root / 'val' / s).exists())

    print(f"\n✅ Extraction complete!")
    print(f"Train images: {train_count:,}")
    print(f"Val images: {val_count:,}")
    print(f"Location: {output_root}")

if __name__ == '__main__':
    main()
