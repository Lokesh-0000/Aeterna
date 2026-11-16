"""
Aeterna ML Vision Training Module.
Provides data loaders, PyTorch CNN architectures, and training execution scripts.
"""

from .dataset import FoodDataset, SyntheticFoodDataset, get_data_loaders
from .model import ConvBlock, FoodClassifierCNN, build_model, export_onnx
from .train import evaluate, run_training, train_one_epoch

__all__ = [
    "FoodDataset",
    "SyntheticFoodDataset",
    "get_data_loaders",
    "ConvBlock",
    "FoodClassifierCNN",
    "build_model",
    "export_onnx",
    "train_one_epoch",
    "evaluate",
    "run_training",
]
