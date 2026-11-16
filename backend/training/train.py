"""
train.py

Production-ready PyTorch CNN training loop for Aeterna Food Vision models.
Includes data ingestion, loss computation, backpropagation, validation metrics,
learning rate scheduling, best-checkpoint saving, and dry-run smoke testing.

Usage:
    # Run a quick smoke test on synthetic data:
    python train.py --dry-run

    # Train on a real dataset:
    python train.py --data-dir /path/to/food101 --epochs 30 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Allow running train.py directly from backend/training or project root
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

try:
    from dataset import get_data_loaders
    from model import FoodClassifierCNN, build_model, export_onnx
except ImportError:
    from .dataset import get_data_loaders
    from .model import FoodClassifierCNN, build_model, export_onnx


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("AeternaTrainer")


# -----------------------------------------------------------------------------
# Training & Evaluation Step Functions
# -----------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> Tuple[float, float]:
    """Runs a single training epoch and returns (mean_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, targets) in enumerate(train_loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()

        # Gradient clipping to avoid exploding gradients
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = (correct / max(total, 1)) * 100.0
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluates the model on validation data and returns (val_loss, val_acc)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in val_loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    val_loss = running_loss / max(total, 1)
    val_acc = (correct / max(total, 1)) * 100.0
    return val_loss, val_acc


# -----------------------------------------------------------------------------
# Main Training Orchestration
# -----------------------------------------------------------------------------
def run_training(
    data_dir: Optional[str] = None,
    weights_dir: str = "../weights",
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    image_size: int = 224,
    num_classes: int = 10,
    device_name: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, float]:
    """
    Main training execution function.
    Returns dictionary with best validation accuracy and final metrics.
    """
    # Determine device
    if device_name:
        device = torch.device(device_name)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    logger.info(f"Using computation device: {device}")

    # Prepare weights output directory
    weights_path = Path(weights_dir).resolve()
    weights_path.mkdir(parents=True, exist_ok=True)

    # If dry-run, set small parameters for fast smoke test
    if dry_run:
        logger.info("Executing DRY-RUN smoke test mode (1 epoch, synthetic data).")
        epochs = 1
        data_dir = None

    # Load Data
    train_loader, val_loader, class_names = get_data_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        image_size=image_size,
        use_synthetic_fallback=True,
    )
    actual_num_classes = len(class_names) if class_names else num_classes

    # Save class names mapping
    classes_file = weights_path / "classes.json"
    with open(classes_file, "w") as f:
        json.dump(class_names, f, indent=2)
    logger.info(f"Class registry ({actual_num_classes} classes) written to {classes_file}")

    # Build Model
    model = build_model(num_classes=actual_num_classes, device=str(device))
    logger.info(f"Initialized FoodClassifierCNN with {actual_num_classes} output classes.")

    # Criterion, Optimizer, Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)

    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
        )

        val_loss, val_acc = evaluate(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step()
        epoch_time = time.time() - epoch_start

        logger.info(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"Time: {epoch_time:.1f}s"
        )

        # Save latest model checkpoint
        latest_path = weights_path / "latest_model.pt"
        if isinstance(model, FoodClassifierCNN):
            model.save_checkpoint(
                latest_path,
                epoch=epoch,
                optimizer=optimizer,
                val_acc=val_acc,
                class_names=class_names,
            )
        else:
            torch.save(model.state_dict(), latest_path)

        # Save best model checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = weights_path / "best_model.pt"
            if isinstance(model, FoodClassifierCNN):
                model.save_checkpoint(
                    best_path,
                    epoch=epoch,
                    optimizer=optimizer,
                    val_acc=val_acc,
                    class_names=class_names,
                )
            else:
                torch.save(model.state_dict(), best_path)
            logger.info(f"--> Best model checkpoint updated at {best_path} (Val Acc: {best_val_acc:.2f}%)")

    total_time = time.time() - start_time
    logger.info(f"Training completed in {total_time:.2f} seconds. Best Val Acc: {best_val_acc:.2f}%.")

    # Export ONNX checkpoint if supported
    try:
        onnx_path = weights_path / "food_classifier.onnx"
        export_onnx(model, onnx_path, image_size=image_size, device=str(device))
        logger.info(f"Exported ONNX deployment model to {onnx_path}")
    except Exception as e:
        logger.warning(f"ONNX export skipped: {e}")

    return {
        "best_val_acc": best_val_acc,
        "total_time_seconds": total_time,
        "epochs_completed": epochs,
    }


# -----------------------------------------------------------------------------
# CLI Entrypoint
# -----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Train Aeterna Food Vision PyTorch CNN")
    parser.add_argument("--data-dir", type=str, default=None, help="Root folder of image dataset")
    parser.add_argument("--weights-dir", type=str, default=str(CURRENT_DIR.parent / "weights"), help="Output directory for model weights")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="L2 weight decay")
    parser.add_argument("--image-size", type=int, default=224, help="Input resolution (square)")
    parser.add_argument("--num-classes", type=int, default=10, help="Number of food classes")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cuda', 'cpu', 'mps')")
    parser.add_argument("--dry-run", action="store_true", help="Perform 1-epoch dry-run test with synthetic data")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(
        data_dir=args.data_dir,
        weights_dir=args.weights_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        image_size=args.image_size,
        num_classes=args.num_classes,
        device_name=args.device,
        dry_run=args.dry_run,
    )
