"""
train.py — Train ResNet-18 on CIFAR-10.

Usage:
    python src/train.py --config configs/phase1.yaml

This script:
  1. Loads config, sets seed, prepares data
  2. Trains ResNet-18 with SGD + cosine LR for 200 epochs
  3. Validates each epoch, saves best checkpoint
  4. Logs everything to CSV + JSON
"""

import argparse
import time

import torch
import torch.nn as nn

from tqdm import tqdm

from utils import (
    set_seed, load_config, save_checkpoint,
    TrainingLogger, AverageMeter, get_device,
)
from datasets import get_cifar10_loaders
from model import build_model


# ------------------------------------------------------------------ #
#  Train / Validate one epoch
# ------------------------------------------------------------------ #

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch. Returns (avg_loss, accuracy %)."""
    model.train()
    losses = AverageMeter()
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.update(loss.item(), images.size(0))
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    acc = 100.0 * correct / total
    return losses.avg, acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Evaluate on val/test set. Returns (avg_loss, accuracy %)."""
    model.eval()
    losses = AverageMeter()
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        losses.update(loss.item(), images.size(0))
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    acc = 100.0 * correct / total
    return losses.avg, acc


# ------------------------------------------------------------------ #
#  Main
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(description="Phase 1: Train ResNet-18 on CIFAR-10")
    parser.add_argument("--config", type=str, default="configs/phase1.yaml",
                        help="Path to config YAML")
    args = parser.parse_args()

    # --- Load config ---
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    # --- Device ---
    device = get_device()

    # --- Data ---
    dcfg = cfg["data"]
    train_loader, val_loader, test_loader = get_cifar10_loaders(
        data_dir=dcfg["data_dir"],
        batch_size=dcfg["batch_size"],
        val_split=dcfg["val_split"],
        num_workers=dcfg["num_workers"],
        pin_memory=dcfg["pin_memory"],
        mean=tuple(dcfg["mean"]),
        std=tuple(dcfg["std"]),
        seed=cfg["seed"],
    )

    # --- Model ---
    model = build_model(num_classes=cfg["model"]["num_classes"])
    model = model.to(device)

    # --- Loss, Optimizer, Scheduler ---
    criterion = nn.CrossEntropyLoss()

    tcfg = cfg["training"]
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=tcfg["lr"],
        momentum=tcfg["momentum"],
        weight_decay=tcfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=tcfg["epochs"]
    )

    # --- Logger ---
    logger = TrainingLogger(log_dir=cfg["logging"]["log_dir"])

    # --- Training loop ---
    best_val_acc = 0.0
    print(f"\n{'='*60}")
    print(f"  Training ResNet-18 on CIFAR-10  ({tcfg['epochs']} epochs)")
    print(f"{'='*60}\n")

    for epoch in range(1, tcfg["epochs"] + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        # Log
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 2),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 2),
            "lr": round(lr, 6),
            "time_s": round(elapsed, 1),
        }
        logger.log(record)

        # Print progress
        print(
            f"Epoch {epoch:>3d}/{tcfg['epochs']}  │  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.2f}%  │  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.2f}%  │  "
            f"lr={lr:.6f}  │  {elapsed:.1f}s"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "train_acc": train_acc,
                },
                save_dir=cfg["checkpoint"]["save_dir"],
                filename="best_model.pth",
            )

    # Save final log as JSON too
    logger.save_json()

    print(f"\n{'='*60}")
    print(f"  Training complete.  Best val accuracy: {best_val_acc:.2f}%")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
