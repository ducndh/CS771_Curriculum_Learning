"""
Main training loop for curriculum learning experiments
Supports:
- Multi-source data (real, synthetic, weak)
- Auxiliary BatchNorm
- Confidence-based reweighting
- Curriculum learning with stage transitions
- Distributed training (DDP)
"""
import os
import time
from pathlib import Path
from typing import Dict, Optional
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from models.resnet import ResNet18WithAuxBN
from data.multi_source_dataset import CurriculumScheduler


class ConfidenceReweightedLoss(nn.Module):
    """
    Cross-entropy loss with confidence-based sample reweighting
    For handling noisy labels from weak supervision
    """

    def __init__(self, beta: float = 0.999):
        """
        Args:
            beta: Momentum for confidence smoothing (higher = more smoothing)
        """
        super().__init__()
        self.beta = beta
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        confidences: torch.Tensor,
        sources: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute reweighted loss
        """
        # Compute base loss
        losses = self.ce_loss(logits, labels)

        # Apply confidence reweighting only for weak supervision samples
        weights = torch.ones_like(confidences)
        weak_mask = (sources == 2)

        if weak_mask.any():
            # Reweight weak supervision samples by confidence
            weights[weak_mask] = confidences[weak_mask]

        # Weighted average (Added epsilon to prevent division by zero)
        weighted_loss = (losses * weights).sum() / (weights.sum() + 1e-8)

        return weighted_loss


class Trainer:
    """Main training class"""

    def __init__(
        self,
        model: ResNet18WithAuxBN,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: optim.Optimizer,
        scheduler: optim.lr_scheduler._LRScheduler,
        config: Dict,
        curriculum_scheduler: Optional[CurriculumScheduler] = None,
        device: str = "cuda",
        rank: int = 0,
        world_size: int = 1
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.lr_scheduler = scheduler
        self.config = config
        self.curriculum_scheduler = curriculum_scheduler
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.is_main_process = (rank == 0)

        # Loss function
        use_reweighting = config.get('use_reweighting', True)
        if use_reweighting:
            self.criterion = ConfidenceReweightedLoss(beta=config.get('reweight_beta', 0.999))
        else:
            self.criterion = nn.CrossEntropyLoss()

        # Mixed precision training
        self.use_amp = config.get('use_amp', True)
        # UPDATED: New syntax for GradScaler
        self.scaler = GradScaler('cuda') if self.use_amp else None

        # Logging
        if self.is_main_process:
            strategy_name = config.get('strategy', 'unknown')
            log_dir = Path(config.get('log_dir', './experiments/logs')) / strategy_name
            log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(log_dir)
            self.log_dir = log_dir

            # Checkpoint directory
            self.checkpoint_dir = Path(config.get('checkpoint_dir', './experiments/checkpoints')) / strategy_name
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.writer = None
            self.log_dir = None
            self.checkpoint_dir = None

        # Tracking
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_acc = 0.0
        self.best_val_loss = float('inf')
        self.current_stage = 0

        # Sample budget tracking
        self.total_sample_budget = config.get('total_sample_budget', 135000)
        self.samples_per_epoch = config.get('samples_per_epoch', 500)
        self.total_samples_seen = 0

        self.train_losses = []
        self.val_accuracies = []

    @property
    def raw_model(self):
        """Helper to get the underlying model whether DDP is used or not"""
        if hasattr(self.model, 'module'):
            return self.model.module
        return self.model

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()

        total_loss = 0.0
        correct = 0
        total = 0
        source_counts = {0: 0, 1: 0, 2: 0}  # real, synthetic, weak
        epoch_samples = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch} [Stage {self.current_stage + 1}]", disable=not self.is_main_process)

        for batch_idx, batch_data in enumerate(pbar):
            images, labels, sources, confidences = batch_data
            images = images.to(self.device)
            labels = labels.to(self.device)
            sources = sources.to(self.device)
            confidences = confidences.to(self.device)

            batch_size = images.size(0)

            # Set model mode based on data source (majority vote)
            # UPDATED: Use the raw_model property for clean access
            if (sources == 1).sum() > len(sources) // 2:
                self.raw_model.set_data_mode('synthetic')
                data_mode = 'synthetic'
            else:
                self.raw_model.set_data_mode('real')
                data_mode = 'real'

            # Forward pass with mixed precision
            if self.use_amp:
                # UPDATED: New syntax for autocast
                with autocast('cuda'):
                    logits = self.model(images)
                    loss = self.criterion(logits, labels, confidences, sources)
            else:
                logits = self.model(images)
                loss = self.criterion(logits, labels, confidences, sources)

            # Backward pass
            self.optimizer.zero_grad()

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            # Track metrics
            total_loss += loss.item()
            _, predicted = logits.max(1)
            total += batch_size
            correct += predicted.eq(labels).sum().item()
            epoch_samples += batch_size

            # Count source distribution
            for src in sources.cpu().numpy():
                source_counts[int(src)] += 1

            # Update progress bar
            if self.is_main_process:
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100.*correct/total:.2f}%',
                    'mode': data_mode,
                    'samples': f'{self.total_samples_seen + epoch_samples}/{self.total_sample_budget}'
                })

            self.global_step += 1

        # Update total samples seen
        self.total_samples_seen += epoch_samples

        # Compute epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total

        # Log source distribution
        total_samples = sum(source_counts.values())
        source_ratios = {k: v/total_samples for k, v in source_counts.items()} if total_samples > 0 else {0:0, 1:0, 2:0}

        metrics = {
            'loss': avg_loss,
            'accuracy': accuracy,
            'real_ratio': source_ratios.get(0, 0),
            'synthetic_ratio': source_ratios.get(1, 0),
            'weak_ratio': source_ratios.get(2, 0),
            'epoch_samples': epoch_samples
        }

        return metrics

    def validate(self) -> Dict[str, float]:
        """Validate model"""
        self.model.eval()
        # UPDATED: Use raw_model helper
        self.raw_model.set_data_mode('real')  # Use real BN for validation

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc="Validation", disable=not self.is_main_process):
                images = images.to(self.device)
                labels = labels.to(self.device)

                logits = self.model(images)
                loss = nn.functional.cross_entropy(logits, labels)

                total_loss += loss.item()
                _, predicted = logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total

        return {
            'loss': avg_loss,
            'accuracy': accuracy
        }

    def save_checkpoint(self, filename: str, stage: int = None):
        """Save model checkpoint (strategy-specific and optionally stage-specific)"""
        if not self.is_main_process:
            return

        # Use the strategy-specific checkpoint_dir set in __init__
        checkpoint_dir = self.checkpoint_dir if self.checkpoint_dir else Path(self.config.get('checkpoint_dir', './experiments/checkpoints'))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Add stage info to filename if provided
        if stage is not None:
            base, ext = filename.rsplit('.', 1)
            filename = f"{base}_stage{stage}.{ext}"

        checkpoint = {
            'epoch': self.current_epoch,
            'stage': self.current_stage,
            # UPDATED: Use raw_model to get state dict cleanly
            'model_state_dict': self.raw_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.lr_scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'config': self.config
        }

        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        torch.save(checkpoint, checkpoint_dir / filename)
        print(f"Saved checkpoint: {checkpoint_dir / filename}")

    def train(self, num_epochs: int = None, stage_epochs: list = None):
        """
        Main training loop with support for multi-stage curriculum learning
        """
        # Determine training schedule
        if stage_epochs is not None:
            total_epochs = sum(stage_epochs)
            num_stages = len(stage_epochs)
            stage_boundaries = np.cumsum([0] + stage_epochs).tolist()
        else:
            # Backward compatibility: single stage
            total_epochs = num_epochs if num_epochs is not None else 270
            num_stages = 1
            stage_epochs = [total_epochs]
            stage_boundaries = [0, total_epochs]

        if self.is_main_process:
            print(f"\n{'='*70}")
            print(f"Training Configuration:")
            print(f"  Strategy: {self.config.get('name', 'unknown')}")
            print(f"  Total epochs: {total_epochs}")
            print(f"  Num stages: {num_stages}")
            print(f"  Epochs per stage: {stage_epochs}")
            print(f"  Sample budget: {self.total_sample_budget:,} samples")
            print(f"  Samples per epoch: {self.samples_per_epoch}")
            print(f"  GPUs: {self.world_size}")
            print(f"{'='*70}\n")

        for epoch in range(total_epochs):
            self.current_epoch = epoch

            # Check for stage transition
            for stage_idx in range(num_stages):
                if epoch == stage_boundaries[stage_idx + 1] - 1:
                    # Last epoch of current stage
                    if stage_idx < num_stages - 1 and self.is_main_process:
                        print(f"\n{'='*70}")
                        print(f"🎓 Stage {stage_idx + 1} Complete!")
                        print(f"   Samples seen: {self.total_samples_seen:,}/{self.total_sample_budget:,}")
                        print(f"   Transitioning to Stage {stage_idx + 2}...")
                        print(f"{'='*70}\n")
                        # Save stage checkpoint
                        self.save_checkpoint('stage_complete.pth', stage=stage_idx + 1)
                elif epoch == stage_boundaries[stage_idx + 1]:
                    # First epoch of new stage
                    self.current_stage = stage_idx
                    if self.curriculum_scheduler is not None:
                        self.curriculum_scheduler.advance_stage(self.train_loader.dataset)

            # Set current stage (for progress tracking)
            for stage_idx in range(num_stages):
                if stage_boundaries[stage_idx] <= epoch < stage_boundaries[stage_idx + 1]:
                    self.current_stage = stage_idx
                    break

            # Train one epoch
            train_metrics = self.train_epoch()

            # Validate
            if epoch % self.config.get('eval_freq', 5) == 0 or epoch == total_epochs - 1:
                val_metrics = self.validate()

                # Log metrics
                if self.is_main_process:
                    print(f"\nEpoch {epoch} [Stage {self.current_stage + 1}/{num_stages}]:")
                    print(f"  Train: loss={train_metrics['loss']:.4f}, acc={train_metrics['accuracy']:.2f}%")
                    print(f"  Val: loss={val_metrics['loss']:.4f}, acc={val_metrics['accuracy']:.2f}%")
                    print(f"  Data mix: Real={train_metrics['real_ratio']:.2%}, "
                          f"Syn={train_metrics['synthetic_ratio']:.2%}, "
                          f"Weak={train_metrics['weak_ratio']:.2%}")
                    print(f"  Samples: {self.total_samples_seen:,}/{self.total_sample_budget:,} "
                          f"({100*self.total_samples_seen/self.total_sample_budget:.1f}%)")

                    # Comprehensive TensorBoard logging
                    if self.writer is not None:
                        self.writer.add_scalar('train/loss', train_metrics['loss'], epoch)
                        self.writer.add_scalar('train/accuracy', train_metrics['accuracy'], epoch)
                        self.writer.add_scalar('val/loss', val_metrics['loss'], epoch)
                        self.writer.add_scalar('val/accuracy', val_metrics['accuracy'], epoch)
                        self.writer.add_scalar('data_mix/real_ratio', train_metrics['real_ratio'], epoch)
                        self.writer.add_scalar('data_mix/synthetic_ratio', train_metrics['synthetic_ratio'], epoch)
                        self.writer.add_scalar('data_mix/weak_ratio', train_metrics['weak_ratio'], epoch)
                        self.writer.add_scalar('progress/samples_seen', self.total_samples_seen, epoch)
                        self.writer.add_scalar('progress/sample_budget_percentage',
                                               100 * self.total_samples_seen / self.total_sample_budget, epoch)
                        self.writer.add_scalar('train/learning_rate', self.optimizer.param_groups[0]['lr'], epoch)
                        self.writer.add_scalar('val/best_accuracy', self.best_val_acc, epoch)

                    # Save best model
                    if val_metrics['accuracy'] > self.best_val_acc:
                        self.best_val_acc = val_metrics['accuracy']
                        self.save_checkpoint('best_model.pth')

            # Learning rate scheduling
            self.lr_scheduler.step()

            # Save periodic checkpoint
            if epoch % self.config.get('save_freq', 10) == 0 and self.is_main_process:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pth')

        # Save final model
        if self.is_main_process:
            self.save_checkpoint('final_model.pth')
            print(f"\n{'='*70}")
            print(f"Training Complete!")
            print(f"  Best validation accuracy: {self.best_val_acc:.2f}%")
            print(f"  Total samples seen: {self.total_samples_seen:,}")
            print(f"  Total epochs: {total_epochs}")
            print(f"{'='*70}\n")

            if self.writer is not None:
                self.writer.close()