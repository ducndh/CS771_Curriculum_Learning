"""
Multi-source dataset combining real, synthetic, and weak supervision data
Supports dynamic mixing ratios for curriculum learning
"""
import random
from typing import Dict, List, Tuple, Optional
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np


class MultiSourceDataset(Dataset):
    """
    Combined dataset from multiple sources with configurable mixing ratios
    """

    def __init__(
        self,
        real_dataset: Optional[Dataset] = None,
        synthetic_dataset: Optional[Dataset] = None,
        weak_dataset: Optional[Dataset] = None,
        mixing_ratios: Tuple[float, float, float] = (1.0, 0.0, 0.0),
        epoch_size: Optional[int] = None
    ):
        """
        Args:
            real_dataset: Real labeled ImageNet dataset
            synthetic_dataset: Synthetic generated dataset
            weak_dataset: Weakly supervised dataset
            mixing_ratios: (real_ratio, synthetic_ratio, weak_ratio)
                          Should sum to 1.0
            epoch_size: Number of samples per epoch (if None, use real dataset size)
        """
        self.real_dataset = real_dataset
        self.synthetic_dataset = synthetic_dataset
        self.weak_dataset = weak_dataset

        self.mixing_ratios = mixing_ratios
        self._validate_ratios()

        # Determine epoch size
        if epoch_size is None:
            if real_dataset is not None:
                self.epoch_size = len(real_dataset)
            elif synthetic_dataset is not None:
                self.epoch_size = len(synthetic_dataset)
            elif weak_dataset is not None:
                self.epoch_size = len(weak_dataset)
            else:
                raise ValueError("At least one dataset must be provided")
        else:
            self.epoch_size = epoch_size

        # Calculate samples per source
        self.samples_per_source = self._calculate_samples_per_source()

        print(f"\nMultiSourceDataset initialized:")
        print(f"  Mixing ratios: Real={mixing_ratios[0]:.2f}, Synthetic={mixing_ratios[1]:.2f}, Weak={mixing_ratios[2]:.2f}")
        print(f"  Samples per epoch: {self.epoch_size}")
        print(f"  Samples per source: Real={self.samples_per_source[0]}, "
              f"Synthetic={self.samples_per_source[1]}, Weak={self.samples_per_source[2]}")

    def _validate_ratios(self):
        """Validate mixing ratios"""
        total = sum(self.mixing_ratios)
        if not (0.99 <= total <= 1.01):  # Allow small floating point errors
            raise ValueError(f"Mixing ratios must sum to 1.0, got {total}")

        if self.mixing_ratios[0] > 0 and self.real_dataset is None:
            raise ValueError("Real dataset required for non-zero real ratio")
        if self.mixing_ratios[1] > 0 and self.synthetic_dataset is None:
            raise ValueError("Synthetic dataset required for non-zero synthetic ratio")
        if self.mixing_ratios[2] > 0 and self.weak_dataset is None:
            raise ValueError("Weak dataset required for non-zero weak ratio")

    def _calculate_samples_per_source(self) -> Tuple[int, int, int]:
        """Calculate number of samples to draw from each source"""
        real_samples = int(self.epoch_size * self.mixing_ratios[0])
        synthetic_samples = int(self.epoch_size * self.mixing_ratios[1])
        weak_samples = self.epoch_size - real_samples - synthetic_samples  # Ensure exact sum

        return (real_samples, synthetic_samples, weak_samples)

    def update_mixing_ratios(self, new_ratios: Tuple[float, float, float]):
        """Update mixing ratios (for curriculum learning stage transitions)"""
        self.mixing_ratios = new_ratios
        self._validate_ratios()
        self.samples_per_source = self._calculate_samples_per_source()

        print(f"\nUpdated mixing ratios: Real={new_ratios[0]:.2f}, "
              f"Synthetic={new_ratios[1]:.2f}, Weak={new_ratios[2]:.2f}")

    def __len__(self):
        return self.epoch_size

    def __getitem__(self, idx):
        """
        Sample from sources according to mixing ratios

        Returns:
            image: Image tensor
            label: Class label
            source: Source indicator (0=real, 1=synthetic, 2=weak)
            confidence: Confidence score (1.0 for real/synthetic, variable for weak)
        """
        # Determine which source to sample from
        # Create sampling probability based on position in epoch
        real_samples, synthetic_samples, weak_samples = self.samples_per_source

        if idx < real_samples:
            source = 0  # Real
        elif idx < real_samples + synthetic_samples:
            source = 1  # Synthetic
        else:
            source = 2  # Weak

        # Sample from the selected source
        if source == 0:  # Real
            sample_idx = random.randint(0, len(self.real_dataset) - 1)
            img, label = self.real_dataset[sample_idx]
            confidence = 1.0

        elif source == 1:  # Synthetic
            sample_idx = random.randint(0, len(self.synthetic_dataset) - 1)
            img, label = self.synthetic_dataset[sample_idx]
            confidence = 1.0

        else:  # Weak
            sample_idx = random.randint(0, len(self.weak_dataset) - 1)
            if len(self.weak_dataset[sample_idx]) == 3:
                # Weak dataset returns (img, label, confidence)
                img, label, confidence = self.weak_dataset[sample_idx]
            else:
                # Standard dataset
                img, label = self.weak_dataset[sample_idx]
                confidence = 0.5  # Default confidence for weak labels

        return img, label, source, confidence


def build_multi_source_dataloader(
    real_dataset: Optional[Dataset] = None,
    synthetic_dataset: Optional[Dataset] = None,
    weak_dataset: Optional[Dataset] = None,
    mixing_ratios: Tuple[float, float, float] = (1.0, 0.0, 0.0),
    batch_size: int = 256,
    num_workers: int = 4,
    shuffle: bool = True,
    epoch_size: Optional[int] = None
) -> DataLoader:
    """
    Build multi-source data loader

    Args:
        real_dataset: Real labeled dataset
        synthetic_dataset: Synthetic dataset
        weak_dataset: Weak supervision dataset
        mixing_ratios: (real, synthetic, weak) ratios
        batch_size: Batch size
        num_workers: Number of data loading workers
        shuffle: Whether to shuffle
        epoch_size: Samples per epoch

    Returns:
        DataLoader with multi-source sampling
    """
    dataset = MultiSourceDataset(
        real_dataset=real_dataset,
        synthetic_dataset=synthetic_dataset,
        weak_dataset=weak_dataset,
        mixing_ratios=mixing_ratios,
        epoch_size=epoch_size
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    return dataloader


class CurriculumScheduler:
    """
    Manages curriculum learning stage transitions
    """

    def __init__(
        self,
        mixing_schedule: List[Tuple[float, float, float]],
        stage_epochs: int
    ):
        """
        Args:
            mixing_schedule: List of mixing ratios for each stage
            stage_epochs: Number of epochs per stage
        """
        self.mixing_schedule = mixing_schedule
        self.stage_epochs = stage_epochs
        self.num_stages = len(mixing_schedule)

        self.current_stage = 0
        self.current_epoch = 0

    def get_current_mixing_ratios(self) -> Tuple[float, float, float]:
        """Get mixing ratios for current stage"""
        return self.mixing_schedule[self.current_stage]

    def should_transition(self) -> bool:
        """Check if should transition to next stage"""
        return (self.current_epoch + 1) % self.stage_epochs == 0 and \
               self.current_stage < self.num_stages - 1

    def step(self, dataset: MultiSourceDataset) -> bool:
        """
        Update epoch counter and transition stages if needed

        Args:
            dataset: MultiSourceDataset to update

        Returns:
            True if stage transition occurred
        """
        self.current_epoch += 1

        if self.should_transition():
            self.current_stage += 1
            new_ratios = self.mixing_schedule[self.current_stage]
            dataset.update_mixing_ratios(new_ratios)
            print(f"\n{'='*60}")
            print(f"Stage transition: {self.current_stage}/{self.num_stages}")
            print(f"New mixing ratios: {new_ratios}")
            print(f"{'='*60}\n")
            return True

        return False

    def get_stage_info(self) -> Dict:
        """Get current stage information"""
        return {
            "stage": self.current_stage,
            "num_stages": self.num_stages,
            "epoch_in_stage": self.current_epoch % self.stage_epochs,
            "mixing_ratios": self.mixing_schedule[self.current_stage]
        }


if __name__ == "__main__":
    # Test multi-source dataset
    print("Testing MultiSourceDataset...")

    # Create dummy datasets
    from torch.utils.data import TensorDataset
    real_data = TensorDataset(torch.randn(1000, 3, 224, 224), torch.randint(0, 100, (1000,)))
    synthetic_data = TensorDataset(torch.randn(5000, 3, 224, 224), torch.randint(0, 100, (5000,)))
    weak_data = TensorDataset(torch.randn(2000, 3, 224, 224), torch.randint(0, 100, (2000,)))

    # Test different mixing ratios
    print("\n1. Real only (B1):")
    dataset = MultiSourceDataset(real_data, None, None, (1.0, 0.0, 0.0))

    print("\n2. Uniform mix (B2):")
    dataset = MultiSourceDataset(real_data, synthetic_data, weak_data, (0.33, 0.33, 0.34))

    print("\n3. Curriculum (C2):")
    scheduler = CurriculumScheduler(
        mixing_schedule=[
            (0.0, 0.0, 1.0),  # Stage 1: Weak only
            (0.0, 0.5, 0.5),  # Stage 2: Weak + Synthetic
            (0.33, 0.33, 0.34)  # Stage 3: All
        ],
        stage_epochs=30
    )

    dataset = MultiSourceDataset(real_data, synthetic_data, weak_data, scheduler.get_current_mixing_ratios())

    for epoch in range(90):
        if scheduler.step(dataset):
            print(f"Epoch {epoch}: Stage transition!")

    print("\nTest complete!")
