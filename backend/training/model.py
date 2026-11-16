"""
model.py

PyTorch Convolutional Neural Network (CNN) architecture for food image classification.
Designed for high accuracy, moderate parameter footprint, and low-latency inference.
Supports saving/loading checkpoints and exporting to ONNX format for deployment.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Reusable Convolutional Building Block
# -----------------------------------------------------------------------------
class ConvBlock(nn.Module):
    """
    Standard convolutional block: Conv2d -> BatchNorm2d -> ReLU -> (optional MaxPool2d).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        pool: bool = False,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,  # BatchNorm includes bias
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.act(self.bn(self.conv(x))))


# -----------------------------------------------------------------------------
# Food Classifier CNN Architecture
# -----------------------------------------------------------------------------
class FoodClassifierCNN(nn.Module):
    """
    Deep CNN with 5 feature extraction stages and an adaptive classification head.
    
    Architecture:
      Stage 1: 3   -> 32  (Pool to 112x112)
      Stage 2: 32  -> 64  (Pool to 56x56)
      Stage 3: 64  -> 128 (Pool to 28x28)
      Stage 4: 128 -> 256 (Pool to 14x14)
      Stage 5: 256 -> 512 (Pool to 7x7)
      Head:    AdaptiveAvgPool2d(1x1) -> Flatten -> Dropout(0.4) -> Linear(512, 256) -> Dropout(0.3) -> Linear(256, num_classes)
    """

    def __init__(
        self,
        num_classes: int = 10,
        dropout_rate: float = 0.35,
        in_channels: int = 3,
    ):
        super().__init__()
        self.num_classes = num_classes

        # Feature Extractor Stages
        self.features = nn.Sequential(
            ConvBlock(in_channels, 32, kernel_size=3, padding=1, pool=True),    # -> 32 x 112 x 112
            ConvBlock(32, 64, kernel_size=3, padding=1, pool=True),             # -> 64 x 56 x 56
            ConvBlock(64, 128, kernel_size=3, padding=1, pool=True),            # -> 128 x 28 x 28
            ConvBlock(128, 256, kernel_size=3, padding=1, pool=True),           # -> 256 x 14 x 14
            ConvBlock(256, 512, kernel_size=3, padding=1, pool=True),           # -> 512 x 7 x 7
        )

        # Global Pooling ensures resilience to variable input resolutions
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.8),
            nn.Linear(256, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Kaiming normal initialization for conv layers, normal for linear."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns softmax probabilities across all food classes."""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def save_checkpoint(
        self,
        filepath: str | Path,
        epoch: int = 0,
        optimizer: Optional[torch.optim.Optimizer] = None,
        val_acc: float = 0.0,
        class_names: Optional[List[str]] = None,
    ) -> None:
        """Saves weights along with training metadata."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model_state_dict": self.state_dict(),
            "num_classes": self.num_classes,
            "epoch": epoch,
            "val_acc": val_acc,
            "class_names": class_names or [],
        }
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()

        torch.save(payload, filepath)

    @classmethod
    def load_from_checkpoint(
        cls,
        filepath: str | Path,
        device: str = "cpu",
    ) -> Tuple[FoodClassifierCNN, Dict]:
        """Loads model weights and returns (model, metadata_dict)."""
        checkpoint = torch.load(filepath, map_location=device)
        num_classes = checkpoint.get("num_classes", 10)
        model = cls(num_classes=num_classes)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        return model, checkpoint


# -----------------------------------------------------------------------------
# Factory & Export Utilities
# -----------------------------------------------------------------------------
def build_model(
    num_classes: int = 10,
    pretrained_backbone: bool = False,
    device: str = "cpu",
) -> nn.Module:
    """
    Factory that returns the food classification model.
    Optionally wraps a MobileNetV3 backbone if pretrained_backbone is requested.
    """
    if pretrained_backbone:
        try:
            import torchvision.models as models
            model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
            in_features = model.classifier[3].in_features
            model.classifier[3] = nn.Linear(in_features, num_classes)
            return model.to(device)
        except Exception:
            pass  # Fall back to custom CNN

    model = FoodClassifierCNN(num_classes=num_classes)
    return model.to(device)


def export_onnx(
    model: nn.Module,
    output_path: str | Path,
    image_size: int = 224,
    device: str = "cpu",
) -> None:
    """Exports model to ONNX for production serving and edge inference."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy_input = torch.randn(1, 3, image_size, image_size, device=device)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
