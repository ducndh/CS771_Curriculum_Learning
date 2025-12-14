# Curriculum Learning with Weak Supervision for ImageNet Classification

**CVPR 2025 Format Final Report**

[![Paper](https://img.shields.io/badge/Paper-PDF-red)](final_report/cvpr_report.pdf)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

This repository contains the complete implementation for our comprehensive study on curriculum learning with weak supervision. We systematically evaluate **24 training strategies** across **800+ GPU-hours** to answer critical questions about data diversity, synthetic data quality, weak label effectiveness, and curriculum design.

### Key Findings

1. **Dataset Diversity > Repetition**: 128K unique images achieve 80.62% vs. 79.12% for 50K repeated images (+1.50%)
2. **Naive Synthetic Data is Toxic**: Real+Synthetic fails catastrophically (1%) while Real+Weak succeeds (79%)
3. **CLIP ≈ Random Noise**: CLIP weak labels (81% overall) perform no better than random noise (75% uniform) due to per-class variance
4. **Real Data Provides Strong Anchor**: Adding 50K clean images to weak supervision improves by +2.62%
5. **Curriculum Helps When Data-Limited**: 5-stage gradual curriculum (79.62%) mitigates synthetic toxicity when exposure <25%

## Results Summary

| Rank | Strategy | Accuracy | Description |
|------|----------|----------|-------------|
| 1 | B1-all | **80.62%** | Full real diversity (128K images) |
| 2 | B5-N2 | **80.18%** | Real (50K) + CLIP weak (78K) |
| 3 | C5 | **79.62%** | Best curriculum (5-stage gradual) |
| 4 | B5 | **79.12%** | Real (50K) + Random weak (78K) |
| FAILED | B4 | **1.00%** | Real + Synthetic (catastrophic) |
| FAILED | B2 | **1.00%** | Synthetic-only (catastrophic) |

**Complete results for all 24 strategies in [RESULTS.md](docs/RESULTS.md)**

## Repository Structure

```
CS771_Curriculum_Learning/
├── README.md                    # This file
├── REPLICATION.md              # Step-by-step replication guide
├── requirements.txt            # Python dependencies
├── setup.sh                    # Environment setup script
│
├── config/                     # Configuration files
│   ├── training_configs.py     # All 24 training strategies
│   ├── selected_classes.json   # ImageNet-100 class selection
│   └── diverse_prompts.json    # Synthetic generation prompts
│
├── data/                       # Data preparation modules
│   ├── imagenet_loader.py      # ImageNet data loading
│   ├── weak_supervision.py     # Weak label generation (N1, N2)
│   ├── multi_source_dataset.py # Multi-source data handling
│   └── synthetic_generator.py  # Synthetic image generation
│
├── models/                     # Model architectures
│   └── resnet.py              # ResNet-18 with Auxiliary BatchNorm
│
├── training/                   # Training logic
│   ├── trainer.py             # Main training loop
│   └── curriculum_scheduler.py # Curriculum scheduling
│
├── evaluation/                 # Evaluation scripts
│   └── evaluate.py            # Model evaluation utilities
│
├── scripts/                    # End-to-end pipeline scripts
│   ├── 01_prepare_data.py     # Download and prepare ImageNet-100
│   ├── 02_generate_weak_labels.py # Generate N1/N2 weak labels
│   ├── 03_generate_synthetic.py   # Generate synthetic images
│   ├── 04_train.py            # Train single strategy
│   ├── 05_evaluate.py         # Evaluate trained models
│   └── utils/                 # Helper utilities
│
├── final_report/              # Paper and results
│   ├── cvpr_report.pdf        # Final CVPR-format report
│   ├── cvpr_report.tex        # LaTeX source
│   └── figures/               # All figures
│
└── docs/                      # Additional documentation
    ├── RESULTS.md             # Complete experimental results
    ├── SYNTHETIC_ANALYSIS.md  # Synthetic data failure analysis
    └── CURRICULUM_DESIGN.md   # Curriculum design principles
```

## Quick Start

### 1. Setup Environment

```bash
# Clone repository
git clone https://github.com/yourusername/CS771_Curriculum_Learning.git
cd CS771_Curriculum_Learning

# Create conda environment
conda create -n cs771 python=3.8
conda activate cs771

# Install dependencies
pip install -r requirements.txt

# Or use setup script
bash setup.sh
```

### 2. Prepare Data

```bash
# Download ImageNet (requires credentials)
# Place ImageNet in data/imagenet_raw/

# Extract ImageNet-100 subset
python scripts/01_prepare_data.py --imagenet_dir data/imagenet_raw --output_dir data/imagenet100

# Generate weak labels
python scripts/02_generate_weak_labels.py --type N1  # Random 25% noise
python scripts/02_generate_weak_labels.py --type N2  # CLIP zero-shot

# (Optional) Generate synthetic images
python scripts/03_generate_synthetic.py --num_images 100000
```

### 3. Train a Strategy

```bash
# Train baseline: Real + CLIP weak (B5-N2)
python scripts/04_train.py --strategy B5-N2 --gpu 0

# Train best curriculum (C5)
python scripts/04_train.py --strategy C5 --gpu 0

# Train all strategies (requires multiple GPUs)
bash scripts/launch_all_training.sh
```

### 4. Evaluate

```bash
# Evaluate single model
python scripts/05_evaluate.py --checkpoint checkpoints/B5-N2_best.pth

# Evaluate all models
python scripts/05_evaluate.py --checkpoint_dir checkpoints/ --output results.json
```

## Detailed Replication Guide

See **[REPLICATION.md](REPLICATION.md)** for complete step-by-step instructions to replicate all 24 experiments.

## Key Configurations

### Training Strategies

We evaluate 24 strategies across 3 categories:

**Baselines (B1-B7):**
- B1-all: Full real data (128K)
- B3/B3-N2: Weak-only (Random/CLIP)
- B5/B5-N2: Real + Weak (Random/CLIP)
- B2: Synthetic-only ❌
- B4: Real + Synthetic ❌
- B6: Synthetic + Weak
- B7: All mixed

**Curricula (C1-C6):**
- C5: R→W→S+W→R+W→R+S+W (5-stage gradual) ⭐ Best
- C6: R+S+W→S+W→W (Reverse curriculum)
- C1-C4: Various 3-stage orderings

**Sequential/Additive (C*-Sep/Add):**
- Sequential: One source per stage (e.g., R→S→W)
- Additive: Progressively add sources (e.g., R→R+S→R+S+W)

See `config/training_configs.py` for complete definitions.

### Hyperparameters

All experiments use:
- **Model**: ResNet-18 with Auxiliary BatchNorm
- **Optimizer**: SGD (momentum=0.9, weight decay=5e-4)
- **Learning rate**: 0.1 with cosine decay
- **Batch size**: 256
- **Sample budget**: ~3.0M samples per strategy (fair comparison)
- **Data augmentation**: Random crop, horizontal flip, normalization

## Hardware Requirements

**Minimum:**
- 1× GPU (16GB+ VRAM) for single strategy training
- 100GB disk space (ImageNet-100 + synthetic data)
- 32GB RAM

**Recommended (full replication):**
- 8× GPUs (A100 40GB) for parallel training
- 500GB disk space
- 128GB RAM
- Estimated time: ~5 days wall-clock (distributed)

## Citation

If you find this work useful, please cite:

```bibtex
@article{nguyen2025curriculum,
  title={Curriculum Learning with Weak Supervision for ImageNet Classification},
  author={Nguyen, Duke},
  journal={CS 771 Final Report},
  year={2025},
  institution={University of Wisconsin-Madison}
}
```

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## Acknowledgments

- ImageNet dataset: [ILSVRC](https://www.image-net.org/)
- CLIP model: [OpenAI CLIP](https://github.com/openai/CLIP)
- Stable Diffusion: [CompVis](https://github.com/CompVis/stable-diffusion)
- Auxiliary BatchNorm inspiration: [Yu et al., TMLR 2025](https://arxiv.org/abs/2302.12730)

## Contact

**Author:** Duke Nguyen
**Email:** dnguyen37@wisc.edu
**Institution:** University of Wisconsin-Madison

For questions or issues, please open a GitHub issue or contact via email.

## Updates

- **Dec 2025**: Initial release with all 24 experimental results
- Complete code, trained models, and CVPR-format report

---

**⭐ Star this repo if you find it useful!**
