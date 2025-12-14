#!/usr/bin/env python3
"""
Main training script for curriculum learning experiments
Supports all 7 strategies (B1-B3, C1-C4) with fair sample budgets

Usage:
    # Single GPU training
    python scripts/train.py --strategy B1 --gpus 0 \
        --imagenet_root data/selected_100 \
        --synthetic_root experiments/02_data_generation/synthetic/S1_standard \
        --weak_root experiments/weak_supervision

    # Multi-GPU training (DDP)
    python scripts/train.py --strategy C2 --gpus 0,1,2,3 \
        --imagenet_root data/selected_100 \
        --synthetic_root experiments/02_data_generation/synthetic/S1_standard \
        --weak_root experiments/weak_supervision
"""
import argparse
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config.training_configs_fair_epochs import get_config
from models.resnet import ResNet18WithAuxBN
from data.multi_source_dataset import MultiSourceDataset
from training.trainer import Trainer, ConfidenceReweightedLoss


def setup_distributed(rank, world_size):
    """Initialize distributed training"""
    os.environ['MASTER_ADDR'] = 'localhost'
    
    # FIX 1: Use environment variable for port (prevents collisions)
    if 'MASTER_PORT' not in os.environ:
        os.environ['MASTER_PORT'] = '12355'
        
    dist.init_process_group(
        backend='nccl',
        init_method='env://',
        world_size=world_size,
        rank=rank
    )
    torch.cuda.set_device(rank)
    
    # FIX 2: Enable Cudnn Benchmark for speed
    torch.backends.cudnn.benchmark = True


def cleanup_distributed():
    """Clean up distributed training"""
    dist.destroy_process_group()


def build_imagenet_dataset(root, split='train', image_size=224):
    """Build ImageNet dataset"""
    if split == 'train':
        transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    dataset = datasets.ImageFolder(os.path.join(root, split), transform=transform)
    return dataset


def build_synthetic_dataset(root, image_size=224):
    """Build synthetic dataset (S1)"""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = datasets.ImageFolder(root, transform=transform)
    return dataset


def build_weak_dataset(imagenet_root, weak_labels_path, image_size=224, weak_type='N1'):
    """Build weakly supervised dataset (uses WEAK subset with noisy labels)"""
    # Use same augmentation as real data
    transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load WEAK subset (78K images from split)
    weak_imagenet_root = imagenet_root.replace('selected_100', 'selected_100_weak')
    base_dataset = datasets.ImageFolder(os.path.join(weak_imagenet_root, 'train'), transform=transform)

    # Construct weak labels path based on type
    weak_root = weak_labels_path
    if weak_type == 'N2':
        weak_file = os.path.join(weak_root, 'N2_clip_noise.txt')
    else:  # Default to N1
        weak_file = os.path.join(weak_root, 'N1_synthetic_noise.txt')

    # Load weak labels as dict: {relative_path: label}
    weak_label_map = {}
    with open(weak_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                img_path, label = parts[0], int(parts[1])
                weak_label_map[img_path] = label

    # Map dataset samples to weak labels by path
    new_targets = []
    for img_path, _ in base_dataset.samples:
        # Get relative path from weak directory
        rel_path = os.path.relpath(img_path, os.path.join(weak_imagenet_root, 'train'))
        if rel_path in weak_label_map:
            new_targets.append(weak_label_map[rel_path])
        else:
            print(f"Warning: No weak label found for {rel_path}")
            new_targets.append(0)  # Fallback

    base_dataset.targets = new_targets

    return base_dataset


def train_worker(rank, world_size, args, strategy_config):
    """Training worker for single or distributed training"""

    # Setup distributed if using multiple GPUs
    if world_size > 1:
        setup_distributed(rank, world_size)

    is_main_process = (rank == 0)
    device = torch.device(f'cuda:{rank}')

    if is_main_process:
        print("\n" + "="*80)
        print(f"Training Strategy: {args.strategy} - {strategy_config['name']}")
        print("="*80)
        print(f"Description: {strategy_config['description']}")
        print(f"Total epochs: {sum(strategy_config['stage_epochs'])}")
        print(f"Stage epochs: {strategy_config['stage_epochs']}")
        print(f"Sample budget: {strategy_config['total_sample_budget']:,}")
        print(f"GPUs: {world_size}")
        print("="*80 + "\n")

    # Build datasets
    if is_main_process:
        print("Building datasets...")

    real_dataset = None
    synthetic_dataset = None
    weak_dataset = None

    # Check which datasets are needed for this strategy
    needs_real = any(stage['real'] > 0 for stage in strategy_config['data_sources'])
    needs_synthetic = any(stage['synthetic'] > 0 for stage in strategy_config['data_sources'])
    needs_weak = any(stage['weak'] > 0 for stage in strategy_config['data_sources'])

    # Check for S2/N2 variants
    synthetic_type = strategy_config['data_sources'][0].get('synthetic_type', 'S1')
    weak_type = strategy_config['data_sources'][0].get('weak_type', 'N1')
    use_full_real = strategy_config.get('use_full_real', False)

    if needs_real:
        # Check if we should use FULL dataset (B1-all) or CLEAN subset (others)
        if use_full_real:
            real_root = args.imagenet_root  # Use full dataset (128K images)
            if is_main_process:
                print(f"  Loading Real ImageNet from {real_root}/train (FULL DATASET)")
            real_dataset = build_imagenet_dataset(real_root, split='train')
            if is_main_process:
                print(f"    ✓ {len(real_dataset)} images (FULL dataset before split)")
        else:
            clean_root = args.imagenet_root.replace('selected_100', 'selected_100_clean')
            if is_main_process:
                print(f"  Loading Real ImageNet from {clean_root}/train")
            real_dataset = build_imagenet_dataset(clean_root, split='train')
            if is_main_process:
                print(f"    ✓ {len(real_dataset)} images (CLEAN subset)")

    if needs_synthetic:
        # Use S2 path if specified, otherwise S1
        if synthetic_type == 'S2':
            synthetic_path = args.synthetic_root.replace('S1_standard', 'S2_aggressive')
            if is_main_process:
                print(f"  Loading Synthetic (S2 - CLIP filtered) from {synthetic_path}")
        else:
            synthetic_path = args.synthetic_root
            if is_main_process:
                print(f"  Loading Synthetic (S1) from {synthetic_path}")

        synthetic_dataset = build_synthetic_dataset(synthetic_path)
        if is_main_process:
            print(f"    ✓ {len(synthetic_dataset)} images")

    if needs_weak:
        if is_main_process:
            print(f"  Loading Weak labels (type: {weak_type}) from {args.weak_root}")
        weak_labels_path = args.weak_root  # Will be constructed inside build_weak_dataset
        weak_dataset = build_weak_dataset(args.imagenet_root, weak_labels_path, weak_type=weak_type)
        if is_main_process:
            print(f"    ✓ {len(weak_dataset)} images with {weak_type} noisy labels")

    # Validation dataset
    if is_main_process:
        print(f"  Loading Validation from {args.imagenet_root}/val")
    val_dataset = build_imagenet_dataset(args.imagenet_root, split='val')
    if is_main_process:
        print(f"    ✓ {len(val_dataset)} images\n")

    # Build model
    if is_main_process:
        print("Building model...")

    model = ResNet18WithAuxBN(
        num_classes=100,
        use_auxiliary_bn=True,
        pretrained=False,
        dropout=0.0
    ).to(device)

    if world_size > 1:
        # FIX 3: find_unused_parameters=True prevents crash when using only Real BN
        model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    if is_main_process:
        print(f"  ✓ ResNet-18 with Auxiliary BN\n")

    # Build optimizer and scheduler
    optimizer = optim.SGD(
        model.parameters(),
        lr=0.1,
        momentum=0.9,
        weight_decay=1e-4
    )

    # Scheduler over total epochs
    total_epochs = sum(strategy_config['stage_epochs'])
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(total_epochs * 0.5), int(total_epochs * 0.75)],
        gamma=0.1
    )

    # Build multi-source dataset and loader for Stage 1
    stage_1_config = strategy_config['data_sources'][0]
    real_samples = stage_1_config['real']
    synthetic_samples = stage_1_config['synthetic']
    weak_samples = stage_1_config['weak']

    total_samples = real_samples + synthetic_samples + weak_samples
    mixing_ratios = (
        real_samples / total_samples,
        synthetic_samples / total_samples,
        weak_samples / total_samples
    )

    # FIX: Use total_samples from stage config as epoch_size (full combination approach)
    train_dataset = MultiSourceDataset(
        real_dataset=real_dataset if real_samples > 0 else None,
        synthetic_dataset=synthetic_dataset if synthetic_samples > 0 else None,
        weak_dataset=weak_dataset if weak_samples > 0 else None,
        mixing_ratios=mixing_ratios,
        epoch_size=total_samples  # Use sum of stage's datasets, not fixed samples_per_epoch
    )

    # Build data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=False  # FIXED: Disabled to allow clean stage transitions with ratio updates
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=False  # FIXED: Disabled for consistency
    )

    # Build trainer with comprehensive config
    trainer_config = {
        'strategy': args.strategy,
        'name': strategy_config['name'], # FIX 4: Added name key
        'total_sample_budget': strategy_config['total_sample_budget'],
        'samples_per_epoch': total_samples,  # Use computed total_samples from first stage
        'log_dir': args.output_dir + '/logs',
        'checkpoint_dir': args.output_dir + '/checkpoints',
        'eval_freq': 5,  # Validate every 5 epochs
        'save_freq': 30,  # Save checkpoint every 30 epochs
        'use_amp': True,  # Mixed precision training
        'use_reweighting': True  # Confidence-based reweighting for weak labels
    }

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=trainer_config,
        curriculum_scheduler=None,  # Will handle stage transitions manually
        device=device,
        rank=rank,
        world_size=world_size
    )

    # Train stage by stage
    if is_main_process:
        print("\n" + "="*80)
        print("Starting Training")
        print("="*80 + "\n")

    current_epoch = 0
    for stage_idx, stage_config in enumerate(strategy_config['data_sources']):
        stage_num = stage_idx + 1
        stage_epochs = strategy_config['stage_epochs'][stage_idx]

        if is_main_process:
            print(f"\n{'='*80}")
            print(f"STAGE {stage_num}/{len(strategy_config['data_sources'])}")
            print(f"{'='*80}")
            print(f"Epochs: {current_epoch + 1} → {current_epoch + stage_epochs}")
            print(f"Data mix: {stage_config['real']}R + {stage_config['synthetic']}S1 + {stage_config['weak']}N1")
            print(f"{'='*80}\n")

        # Recreate dataset and dataloader for this stage (if not first stage)
        if stage_idx > 0:
            real_samples = stage_config['real']
            synthetic_samples = stage_config['synthetic']
            weak_samples = stage_config['weak']
            total_samples = real_samples + synthetic_samples + weak_samples

            new_mixing_ratios = (
                real_samples / total_samples,
                synthetic_samples / total_samples,
                weak_samples / total_samples
            )

            # Recreate dataset with new epoch size and mixing ratios
            train_dataset = MultiSourceDataset(
                real_dataset=real_dataset if real_samples > 0 else None,
                synthetic_dataset=synthetic_dataset if synthetic_samples > 0 else None,
                weak_dataset=weak_dataset if weak_samples > 0 else None,
                mixing_ratios=new_mixing_ratios,
                epoch_size=total_samples
            )

            # Recreate dataloader
            train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=8,
                pin_memory=True,
                persistent_workers=False
            )

            # Update trainer's dataloader
            trainer.train_loader = train_loader

        # Train this stage
        trainer.train(num_epochs=stage_epochs)
        current_epoch += stage_epochs

        # Synchronization between stages to prevent DDP crashes
        if stage_idx < len(strategy_config['data_sources']) - 1:  # Not the last stage
            if world_size > 1:
                dist.barrier()  # Synchronize all processes

            # Give DataLoader workers time to finish current epoch
            import time
            time.sleep(2)

            if is_main_process:
                print(f"\n{'='*80}")
                print(f"✓ Stage {stage_num} completed successfully")
                print(f"  Transitioning to Stage {stage_num + 1}...")
                print(f"{'='*80}\n")

    if is_main_process:
        print("\n" + "="*80)
        print("✅ Training Complete!")
        print("="*80)
        print(f"Total epochs: {current_epoch}")
        print(f"Target sample budget: {strategy_config['total_sample_budget']:,}")
        print("="*80 + "\n")

    # Cleanup
    if world_size > 1:
        cleanup_distributed()


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Train curriculum learning strategies")

    # Strategy
    parser.add_argument("--strategy", type=str, required=True,
                        choices=['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7',
                                 'C1-Add', 'C2-Add', 'C3-Add', 'C4-Add',
                                 'C1-Sep', 'C2-Sep', 'C3-Sep', 'C4-Sep',
                                 # Legacy strategies (keep for compatibility)
                                 'C1', 'C2', 'C3', 'C4', 'C5', 'C6',
                                 'C1-N2', 'C1-S2', 'C2-N2', 'C2-S2', 'C2-5stage',
                                 # New experiments (Dec 13)
                                 'B1-all', 'B3-N2', 'B5-N2'],
                        help="Training strategy")

    # Data paths (with defaults for convenience)
    parser.add_argument("--imagenet_root", type=str,
                        default="/nobackup/duken/CS771_Final_Project/data/selected_100",
                        help="Path to ImageNet-100 dataset")
    parser.add_argument("--synthetic_root", type=str,
                        default="/nobackup/duken/CS771_Final_Project/experiments/02_data_generation/synthetic/S1_diverse",
                        help="Path to synthetic data (S1_diverse)")
    parser.add_argument("--weak_root", type=str,
                        default="/nobackup/duken/CS771_Final_Project/experiments/weak_supervision",
                        help="Path to weak supervision labels")

    # Training params
    parser.add_argument("--batch_size", type=int, default=300,
                        help="Batch size per GPU (default 300 uses ~10GB VRAM)")
    parser.add_argument("--gpus", type=str, default="0",
                        help="GPU IDs (e.g., '0,1,2,3')")

    # Output
    parser.add_argument("--output_dir", type=str, default="experiments/training_results",
                        help="Output directory for checkpoints and logs")

    args = parser.parse_args()

    # Load strategy configuration
    strategy_config = get_config(args.strategy)

    # Parse GPU IDs
    gpu_ids = [int(x) for x in args.gpus.split(',')]
    world_size = len(gpu_ids)

    # Set visible GPUs
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "="*80)
    print("Curriculum Learning Training")
    print("="*80)
    print(f"Strategy: {args.strategy} - {strategy_config['name']}")
    print(f"GPUs: {world_size} ({args.gpus})")
    print(f"Batch size: {args.batch_size} per GPU (Total: {args.batch_size * world_size})")
    print(f"Output: {args.output_dir}")
    print("="*80)

    # Launch training
    if world_size > 1:
        mp.spawn(
            train_worker,
            args=(world_size, args, strategy_config),
            nprocs=world_size,
            join=True
        )
    else:
        train_worker(0, 1, args, strategy_config)


if __name__ == "__main__":
    main()