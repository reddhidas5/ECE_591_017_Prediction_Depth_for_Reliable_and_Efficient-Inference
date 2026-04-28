"""
evaluate.py — Final test evaluation and visualization for Phase 1.

Usage:
    python src/evaluate.py --config configs/phase1.yaml

This script:
  1. Loads the best checkpoint
  2. Evaluates on the CIFAR-10 test set
  3. Reports overall accuracy, per-class accuracy, confusion matrix
  4. Plots training curves from the log file
  5. Saves all results and figures to results/
"""

import argparse
import json
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

from utils import set_seed, load_config, load_checkpoint, get_device
from datasets import get_cifar10_loaders
from model import build_model


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


@torch.no_grad()
def evaluate_test(model, test_loader, device):
    """Run model on test set, return all predictions and labels."""
    model.eval()
    all_preds = []
    all_labels = []

    for images, labels in test_loader:
        images = images.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu()
        all_preds.append(preds)
        all_labels.append(labels)

    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    return all_preds, all_labels


def plot_confusion_matrix(labels, preds, classes, save_path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted",
        ylabel="True",
        title="Confusion Matrix — CIFAR-10 Test Set",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[eval] Confusion matrix saved → {save_path}")


def plot_training_curves(log_path, save_dir):
    """Plot loss and accuracy curves from the training log."""
    with open(log_path, "r") as f:
        records = json.load(f)

    epochs     = [r["epoch"] for r in records]
    train_loss = [r["train_loss"] for r in records]
    val_loss   = [r["val_loss"] for r in records]
    train_acc  = [r["train_acc"] for r in records]
    val_acc    = [r["val_acc"] for r in records]
    lrs        = [r["lr"] for r in records]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss
    axes[0].plot(epochs, train_loss, label="Train")
    axes[0].plot(epochs, val_loss, label="Val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curves")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, train_acc, label="Train")
    axes[1].plot(epochs, val_acc, label="Val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy Curves")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Learning rate
    axes[2].plot(epochs, lrs, color="tab:green")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning Rate")
    axes[2].set_title("LR Schedule (Cosine)")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[eval] Training curves saved → {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Evaluate trained model")
    parser.add_argument("--config", type=str, default="configs/phase1.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()

    # --- Data ---
    dcfg = cfg["data"]
    _, _, test_loader = get_cifar10_loaders(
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

    # --- Load best checkpoint ---
    ckpt_path = os.path.join(cfg["checkpoint"]["save_dir"], "best_model.pth")
    ckpt = load_checkpoint(ckpt_path, model)

    # --- Evaluate ---
    preds, labels = evaluate_test(model, test_loader, device)

    overall_acc = 100.0 * (preds == labels).mean()
    print(f"\n{'='*50}")
    print(f"  CIFAR-10 Test Accuracy: {overall_acc:.2f}%")
    print(f"  (Checkpoint from epoch {ckpt.get('epoch', '?')})")
    print(f"{'='*50}\n")

    # Per-class report
    report = classification_report(
        labels, preds,
        target_names=CIFAR10_CLASSES,
        digits=4,
    )
    print(report)

    # --- Save results ---
    results_dir = cfg["logging"]["log_dir"]
    os.makedirs(results_dir, exist_ok=True)

    # Save text report
    report_path = os.path.join(results_dir, "test_results.txt")
    with open(report_path, "w") as f:
        f.write(f"Overall Test Accuracy: {overall_acc:.2f}%\n")
        f.write(f"Checkpoint epoch: {ckpt.get('epoch', '?')}\n\n")
        f.write(report)
    print(f"[eval] Test results saved → {report_path}")

    # Confusion matrix plot
    plot_confusion_matrix(
        labels, preds, CIFAR10_CLASSES,
        save_path=os.path.join(results_dir, "confusion_matrix.png"),
    )

    # Training curves (if log exists)
    log_json = os.path.join(results_dir, "training_log.json")
    if os.path.exists(log_json):
        plot_training_curves(log_json, results_dir)
    else:
        print(f"[eval] No training log found at {log_json} — skipping curve plots.")

    # --- Model info ---
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n[eval] Model parameters: {total_params:,}")
    print(f"[eval] All Phase 1 outputs saved to {results_dir}/")


if __name__ == "__main__":
    main()
