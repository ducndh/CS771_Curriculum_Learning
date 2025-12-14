# Data Directory

## Required Data

### ImageNet-100
Download ImageNet and run:
```bash
python scripts/01_prepare_data.py --imagenet_dir /path/to/imagenet --output_dir data/imagenet100
```

### Weak Labels
```bash
python scripts/02_generate_weak_labels.py --type N1  # Random 25% noise
python scripts/02_generate_weak_labels.py --type N2  # CLIP predictions
```

### Synthetic Images (Optional)
```bash
python scripts/03_generate_synthetic.py --num_images 100000
```

## Not Included
- ImageNet raw (130GB) - Download from official source
- Synthetic images (10GB) - Generate or download
- Processed ImageNet-100 (15GB) - Generate using prep script

See [REPLICATION.md](../REPLICATION.md) for details.
