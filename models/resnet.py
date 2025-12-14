"""
ResNet-18 with Auxiliary BatchNorm for synthetic data
Based on "Diversify, Don't Fine-Tune" (Yu et al., 2025)
"""
import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


class AuxiliaryBatchNorm(nn.Module):
    """
    Auxiliary BatchNorm layer for handling synthetic data
    Maintains separate running statistics for real vs synthetic data
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        # Main BatchNorm (for real data)
        self.bn_real = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)

        # Auxiliary BatchNorm (for synthetic data)
        self.bn_synthetic = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)

        # Mode flag
        self.use_synthetic_bn = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_synthetic_bn:
            return self.bn_synthetic(x)
        else:
            return self.bn_real(x)

    def set_mode(self, use_synthetic: bool):
        """Switch between real and synthetic BN"""
        self.use_synthetic_bn = use_synthetic


class ResNet18WithAuxBN(nn.Module):
    """ResNet-18 with auxiliary BatchNorm for curriculum learning"""

    def __init__(
        self,
        num_classes: int = 100,
        use_auxiliary_bn: bool = True,
        pretrained: bool = False,
        dropout: float = 0.0
    ):
        """
        Args:
            num_classes: Number of output classes
            use_auxiliary_bn: Whether to use auxiliary BatchNorm
            pretrained: Whether to use ImageNet pretrained weights
            dropout: Dropout probability (0 = no dropout)
        """
        super().__init__()

        self.num_classes = num_classes
        self.use_auxiliary_bn = use_auxiliary_bn

        # Load base ResNet-18
        if pretrained:
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            self.backbone = models.resnet18(weights=None)

        # Replace BatchNorm layers with Auxiliary BatchNorm
        if use_auxiliary_bn:
            self._replace_batchnorm_layers()

        # Replace final FC layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()  # Remove original FC

        # Custom classifier head
        if dropout > 0:
            self.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes)
            )
        else:
            self.classifier = nn.Linear(in_features, num_classes)

    def _replace_batchnorm_layers(self):
        """Replace all BatchNorm2d with AuxiliaryBatchNorm"""
        def replace_bn(module):
            for name, child in module.named_children():
                if isinstance(child, nn.BatchNorm2d):
                    # Replace with AuxiliaryBatchNorm
                    aux_bn = AuxiliaryBatchNorm(
                        num_features=child.num_features,
                        eps=child.eps,
                        momentum=child.momentum
                    )
                    setattr(module, name, aux_bn)
                else:
                    replace_bn(child)

        replace_bn(self.backbone)

    def set_data_mode(self, mode: str):
        """
        Set which BatchNorm to use

        Args:
            mode: 'real' or 'synthetic'
        """
        if not self.use_auxiliary_bn:
            return

        use_synthetic = (mode == 'synthetic')

        def set_aux_bn_mode(module):
            for child in module.modules():
                if isinstance(child, AuxiliaryBatchNorm):
                    child.set_mode(use_synthetic)

        set_aux_bn_mode(self.backbone)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract features
        features = self.backbone(x)

        # Classify
        logits = self.classifier(features)

        return logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Get feature representations (for linear probe evaluation)"""
        with torch.no_grad():
            features = self.backbone(x)
        return features


def build_resnet18(
    num_classes: int = 100,
    use_auxiliary_bn: bool = True,
    pretrained: bool = False,
    dropout: float = 0.0
) -> ResNet18WithAuxBN:
    """
    Build ResNet-18 model

    Args:
        num_classes: Number of output classes
        use_auxiliary_bn: Whether to use auxiliary BatchNorm
        pretrained: Whether to use ImageNet pretrained weights
        dropout: Dropout probability

    Returns:
        ResNet18 model
    """
    model = ResNet18WithAuxBN(
        num_classes=num_classes,
        use_auxiliary_bn=use_auxiliary_bn,
        pretrained=pretrained,
        dropout=dropout
    )

    return model


if __name__ == "__main__":
    # Test model
    model = build_resnet18(num_classes=100, use_auxiliary_bn=True)

    # Test forward pass
    x = torch.randn(4, 3, 224, 224)

    # Real data mode
    model.set_data_mode('real')
    out_real = model(x)
    print(f"Real mode output shape: {out_real.shape}")

    # Synthetic data mode
    model.set_data_mode('synthetic')
    out_synthetic = model(x)
    print(f"Synthetic mode output shape: {out_synthetic.shape}")

    # Get features
    features = model.get_features(x)
    print(f"Feature shape: {features.shape}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
