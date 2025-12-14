# Complete Replication Guide

This guide provides step-by-step instructions to replicate all experimental results from our paper. We designed the pipeline to be modular and reproducible.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Environment Setup](#environment-setup)
3. [Data Preparation](#data-preparation)
4. [Weak Label Generation](#weak-label-generation)
5. [Synthetic Data Generation](#synthetic-data-generation)
6. [Training Strategies](#training-strategies)
7. [Evaluation](#evaluation)
8. [Expected Results](#expected-results)
9. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### Hardware

**Minimum Requirements:**
- 1× GPU with 16GB+ VRAM (e.g., V100, RTX 3090, A100)
- 100GB free disk space
- 32GB RAM

**Recommended for Full Replication:**
- 8× GPUs with 40GB VRAM (e.g., A100 40GB)
- 500GB free disk space
- 128GB RAM
- High-speed SSD for data loading

### Software

- Python 3.8+
- CUDA 11.0+ (for GPU support)
- ImageNet dataset (requires ImageNet credentials)
- Git LFS (for large files, optional)

---

## Environment Setup

### Step 1: Clone Repository

```bash
git clone https://github.com/yourusername/CS771_Curriculum_Learning.git
cd CS771_Curriculum_Learning
```

### Step 2: Create Conda Environment

```bash
# Create environment
conda create -n cs771 python=3.8
conda activate cs771

# Install PyTorch (adjust CUDA version as needed)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install other dependencies
pip install -r requirements.txt
```

**requirements.txt contents:**
```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.21.0
Pillow>=9.0.0
tqdm>=4.60.0
matplotlib>=3.5.0
scikit-learn>=1.0.0
clip@git+https://github.com/openai/CLIP.git
diffusers>=0.20.0
transformers>=4.30.0
accelerate>=0.20.0
```

### Step 3: Verify Installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Expected output:
```
PyTorch: 2.0.0+cu118
CUDA: True
```

---

## Data Preparation

### Step 1: Download ImageNet

1. Register at [ImageNet official site](https://image-net.org/download.php)
2. Download ILSVRC2012 training and validation sets
3. Place files in `data/imagenet_raw/`:
   ```
   data/imagenet_raw/
   ├── ILSVRC2012_img_train.tar
   └── ILSVRC2012_img_val.tar
   ```

### Step 2: Extract ImageNet-100 Subset

```bash
python scripts/01_prepare_data.py \
    --imagenet_dir data/imagenet_raw \
    --output_dir data/imagenet100 \
    --num_classes 100
```

**What this does:**
- Selects 100 classes from ImageNet (balanced across superclasses)
- Extracts 128,673 images total
- Creates train/val splits
- Generates metadata files

**Output structure:**
```
data/imagenet100/
├── train/           # 128,673 training images
│   ├── n01440764/
│   ├── n01443537/
│   └── ...
├── val/             # 12,867 validation images
│   ├── n01440764/
│   └── ...
├── metadata.json    # Class information
└── selected_classes.json  # 100 selected class IDs
```

### Step 3: Create Data Splits

For experiments requiring separate clean/weak splits:

```bash
python scripts/create_splits.py \
    --data_dir data/imagenet100/train \
    --clean_split 50600 \
    --weak_split 78073 \
    --output_dir data/imagenet100_split
```

**Output:**
```
data/imagenet100_split/
├── clean/     # 50,600 images (clean labels)
├── weak/      # 78,073 images (for weak labeling)
└── split_metadata.json
```

---

## Weak Label Generation

We test two weak labeling strategies:

### N1: Random 25% Noise

```bash
python scripts/02_generate_weak_labels.py \
    --type N1 \
    --data_dir data/imagenet100_split/weak \
    --output weak_labels_N1.json \
    --noise_rate 0.25
```

**What this does:**
- Randomly flips 25% of labels to wrong classes
- Ensures uniform 75% accuracy across all classes
- Each image has 25% chance of wrong label

### N2: CLIP Zero-Shot Predictions

```bash
python scripts/02_generate_weak_labels.py \
    --type N2 \
    --data_dir data/imagenet100_split/weak \
    --output weak_labels_N2.json \
    --clip_model ViT-B/32
```

**What this does:**
- Uses CLIP ViT-B/32 for zero-shot classification
- Achieves 81% overall accuracy
- **WARNING:** Per-class accuracy ranges 0-100% (class disappearance)

**Expected statistics:**
- N1: 75% uniform accuracy
- N2: 81% overall, std=27.3%, range=[0%, 100%]

---

## Synthetic Data Generation

### Option 1: Pre-generated Synthetic Data

Download our pre-generated synthetic dataset (100K images):

```bash
wget https://[YOUR_URL]/synthetic_s1_diverse_100k.tar.gz
tar -xzf synthetic_s1_diverse_100k.tar.gz -C data/
```

### Option 2: Generate Your Own

**Requirements:**
- GPU with 24GB+ VRAM (for Stable Diffusion)
- ~50 GPU-hours for 100K images

```bash
python scripts/03_generate_synthetic.py \
    --model_id runwayml/stable-diffusion-v1-5 \
    --classes_file config/selected_classes.json \
    --prompts_file config/diverse_prompts.json \
    --num_per_class 1000 \
    --output_dir data/synthetic_s1_diverse \
    --guidance_scale 7.5 \
    --num_styles 5
```

**Parameters:**
- `--num_per_class`: Images per class (1000 = 100K total)
- `--guidance_scale`: 7.5 (ours) vs 2.0 (SOTA - see paper)
- `--num_styles`: 5 generation styles (ours) vs 60 (SOTA)

**⚠️ Note:** Our naive synthetic generation causes catastrophic failures (1% accuracy). This is an important negative result. For SOTA synthetic quality, you would need:
- 600+ prompts per class (vs our 50)
- 60+ generation styles (vs our 5)
- Guidance scale 2.0 (vs our 7.5)
- No photorealism filtering

---

## Training Strategies

### Fair Sample Budget Setup

All strategies use ~3.0M samples for fair comparison. Epochs are adjusted based on dataset size:

| Strategy | Dataset Size | Epochs | Total Samples |
|----------|--------------|--------|---------------|
| B1-all | 128,673 | 23 | 2,959,479 |
| B3-N2 | 78,073 | 38 | 2,966,774 |
| B5-N2 | 128,673 | 23 | 2,959,479 |

### Train Single Strategy

```bash
# Example: Train B5-N2 (Real + CLIP Weak)
python scripts/04_train.py \
    --strategy B5-N2 \
    --gpu 0 \
    --data_dir data/imagenet100_split \
    --weak_labels weak_labels_N2.json \
    --output_dir checkpoints/B5-N2 \
    --epochs 23
```

**Common arguments:**
- `--strategy`: One of 24 strategies (see config/training_configs.py)
- `--gpu`: GPU ID to use
- `--batch_size`: Default 256 (adjust based on VRAM)
- `--workers`: Number of data loading workers (default: 8)

### Train All Strategies (Distributed)

For replicating all 24 experiments:

```bash
# Launch on 8 GPUs
bash scripts/launch_all_training.sh --gpus 8

# Or launch on multiple servers
bash scripts/launch_distributed.sh --servers server1,server2,server3
```

**Estimated time:**
- Single strategy: 30-40 hours (1 GPU)
- All 24 strategies: ~5 days wall-clock (8 GPUs distributed)
- Total GPU-hours: ~800 hours

### Training Configuration Details

**Hyperparameters (consistent across all):**
```python
{
    "model": "resnet18_auxbn",
    "optimizer": "sgd",
    "lr": 0.1,
    "lr_schedule": "cosine",
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "batch_size": 256,
    "augmentation": ["random_crop", "horizontal_flip", "normalize"]
}
```

**Curriculum-specific:**
- Number of stages: 3-5 (depends on strategy)
- Stage transitions: At predefined epoch boundaries
- Data mixing: Varies by strategy (see config/training_configs.py)

---

## Evaluation

### Evaluate Single Model

```bash
python scripts/05_evaluate.py \
    --checkpoint checkpoints/B5-N2/best.pth \
    --data_dir data/imagenet100/val \
    --output results_B5-N2.json
```

**Output:**
```json
{
  "strategy": "B5-N2",
  "accuracy": 80.18,
  "top5_accuracy": 94.32,
  "per_class_accuracy": {...},
  "confusion_matrix": [...]
}
```

### Evaluate All Models

```bash
python scripts/05_evaluate.py \
    --checkpoint_dir checkpoints/ \
    --data_dir data/imagenet100/val \
    --output complete_results.json
```

### Per-Class Analysis

```bash
python scripts/evaluate_per_class.py \
    --checkpoint checkpoints/B5-N2/best.pth \
    --weak_labels weak_labels_N2.json \
    --output per_class_analysis.json
```

This generates:
- Accuracy breakdown by class
- Correlation with weak label quality
- Classes with 0% CLIP accuracy recovery analysis

---

## Expected Results

### Top Strategies

You should obtain results within ±1% of these values (single run):

| Strategy | Expected Accuracy | Our Result |
|----------|-------------------|------------|
| B1-all | 80.6 ± 0.5% | 80.62% |
| B5-N2 | 80.2 ± 0.5% | 80.18% |
| C5 | 79.6 ± 0.5% | 79.62% |
| B5 | 79.1 ± 0.5% | 79.12% |
| C6 | 78.8 ± 0.5% | 78.80% |
| B3 | 77.9 ± 0.5% | 77.86% |
| B3-N2 | 77.6 ± 0.5% | 77.56% |

### Failed Strategies

These should fail catastrophically (important negative results):

| Strategy | Expected | Our Result |
|----------|----------|------------|
| B2 (Synth-only) | 1-5% | 1.00% |
| B4 (Real+Synth) | 1-5% | 1.00% |

**If B2/B4 don't fail:** Check synthetic data quality - you may have accidentally used better generation settings than ours.

### Variance Considerations

We report single-run results. For statistical rigor, we recommend:
- 3-5 runs with different random seeds
- Report mean ± std
- Perform significance testing

---

## Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```
Solution: Reduce batch size
python scripts/04_train.py --strategy B5-N2 --batch_size 128
```

**2. Slow Data Loading**
```
Solution: Increase workers and use SSD
python scripts/04_train.py --strategy B5-N2 --workers 16
```

**3. CLIP Import Error**
```bash
# Reinstall CLIP
pip uninstall clip
pip install git+https://github.com/openai/CLIP.git
```

**4. Synthetic Generation Crashes**
```
Solution: Use mixed precision
python scripts/03_generate_synthetic.py --fp16
```

**5. Different Results**

Possible causes:
- Different PyTorch/CUDA versions
- Different random seed
- Different data augmentation
- GPU-specific numerical precision

Mitigation:
```python
# Set seeds for reproducibility
import random, torch, numpy as np
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
```

### Performance Optimization

**Faster training:**
- Use mixed precision: `--amp`
- Use multiple GPUs: `--multi_gpu`
- Use faster data loading: `--prefetch`

**Lower memory:**
- Gradient accumulation: `--accumulate_steps 2`
- Gradient checkpointing: `--checkpoint_grad`

---

## Verification Checklist

Before claiming successful replication:

- [ ] B1-all achieves 80-81%
- [ ] B5-N2 achieves 79-81%
- [ ] B2 and B4 fail catastrophically (1-5%)
- [ ] B3 (Random) ≈ B3-N2 (CLIP) within 1%
- [ ] C5 beats C1-C4 curricula
- [ ] Synthetic exposure negatively correlates with performance

---

## Advanced: Multi-Server Distributed Training

For full replication across multiple servers:

```bash
# Server 1: Run strategies 1-8
bash scripts/launch_batch.sh --strategies B1-all,B3,B3-N2,B5,B5-N2,B2,B4,B6

# Server 2: Run strategies 9-16
bash scripts/launch_batch.sh --strategies B7,C1,C2,C3,C4,C5,C6,C2-5stage

# Server 3: Run strategies 17-24
bash scripts/launch_batch.sh --strategies C1-Sep,C2-Sep,C3-Sep,C4-Sep,C1-Add,C2-Add,C3-Add,C4-Add
```

---

## Questions?

If you encounter issues not covered here:

1. Check [GitHub Issues](https://github.com/yourusername/CS771_Curriculum_Learning/issues)
2. Review our [FAQ](docs/FAQ.md)
3. Contact: dnguyen37@wisc.edu

---

**Happy Replicating! 🚀**
