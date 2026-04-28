"""
train_probes.py — Train 4 probe heads on frozen backbone.

Usage:
    python src/train_probes.py --config configs/phase2.yaml
"""

import argparse
import os
import json
import time

import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import (
    set_seed, load_config, load_checkpoint, save_checkpoint,
    AverageMeter, get_device,
)
from datasets import get_cifar10_loaders
from model import build_model
from probes import ProbeNetwork


def train_probes_one_epoch(probe_net, loader, criterion, optimizer, device):
    probe_net.train()
    total_loss_meter = AverageMeter()
    num_probes = len(probe_net.probes)
    correct = [0] * num_probes
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        final_logits, probe_logits = probe_net(images)
        loss = sum(criterion(logits, labels) for logits in probe_logits)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss_meter.update(loss.item(), images.size(0))
        total += labels.size(0)
        for i, logits in enumerate(probe_logits):
            correct[i] += logits.argmax(dim=1).eq(labels).sum().item()

    return total_loss_meter.avg, [100.0 * c / total for c in correct]


@torch.no_grad()
def evaluate_probes(probe_net, loader, criterion, device):
    probe_net.eval()
    total_loss_meter = AverageMeter()
    num_probes = len(probe_net.probes)
    correct_probes = [0] * num_probes
    correct_final = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        final_logits, probe_logits = probe_net(images)
        loss = sum(criterion(logits, labels) for logits in probe_logits)
        total_loss_meter.update(loss.item(), images.size(0))
        total += labels.size(0)
        for i, logits in enumerate(probe_logits):
            correct_probes[i] += logits.argmax(dim=1).eq(labels).sum().item()
        correct_final += final_logits.argmax(dim=1).eq(labels).sum().item()

    probe_accs = [100.0 * c / total for c in correct_probes]
    final_acc = 100.0 * correct_final / total
    return total_loss_meter.avg, probe_accs, final_acc


def plot_probe_accuracies(probe_accs, final_acc, save_path):
    labels = ["Probe 1\n(layer1)", "Probe 2\n(layer2)",
              "Probe 3\n(layer3)", "Probe 4\n(layer4)", "Final\nClassifier"]
    accs = probe_accs + [final_acc]
    colors = ["#3b82f6", "#60a5fa", "#93c5fd", "#bfdbfe", "#1e40af"]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, accs, color=colors, edgecolor="white", linewidth=1.5)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{acc:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("Accuracy vs Network Depth — Probe Heads", fontsize=14)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[probes] Accuracy-vs-depth plot saved → {save_path}")


def plot_probe_training_curves(all_records, save_path):
    epochs = [r["epoch"] for r in all_records]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, [r["train_loss"] for r in all_records], label="Train", linewidth=2)
    axes[0].plot(epochs, [r["val_loss"] for r in all_records], label="Val", linewidth=2)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Total Probe Loss")
    axes[0].set_title("Probe Training Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    num_probes = len([k for k in all_records[0] if k.startswith("val_probe")])
    for i in range(num_probes):
        accs = [r[f"val_probe{i+1}_acc"] for r in all_records]
        axes[1].plot(epochs, accs, label=f"Probe {i+1} (layer{i+1})", linewidth=2)
    axes[1].plot(epochs, [r["val_final_acc"] for r in all_records],
                 "--", label="Final classifier", color="black", linewidth=2)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Val Accuracy (%)")
    axes[1].set_title("Probe Accuracy During Training"); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[probes] Training curves saved → {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/phase2.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()

    dcfg = cfg["data"]
    train_loader, val_loader, test_loader = get_cifar10_loaders(
        data_dir=dcfg["data_dir"], batch_size=dcfg["batch_size"],
        val_split=dcfg["val_split"], num_workers=dcfg["num_workers"],
        pin_memory=dcfg["pin_memory"], mean=tuple(dcfg["mean"]),
        std=tuple(dcfg["std"]), seed=cfg["seed"],
    )

    print("\n--- Loading Phase 1 backbone ---")
    backbone = build_model(num_classes=cfg["model"]["num_classes"])
    load_checkpoint(cfg["checkpoint"]["backbone_path"], backbone)
    backbone = backbone.to(device)

    print("\n--- Creating probe network ---")
    probe_net = ProbeNetwork(backbone, num_classes=cfg["model"]["num_classes"])
    probe_net = probe_net.to(device)

    criterion = nn.CrossEntropyLoss()
    pcfg = cfg["probes"]
    optimizer = torch.optim.Adam(probe_net.probes.parameters(),
                                  lr=pcfg["lr"], weight_decay=pcfg["weight_decay"])

    trainable = sum(p.numel() for p in probe_net.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in probe_net.parameters() if not p.requires_grad)
    print(f"[train] Trainable: {trainable:,}  Frozen: {frozen:,}")

    print(f"\n{'='*60}")
    print(f"  Training 4 probe heads  ({pcfg['epochs']} epochs)")
    print(f"{'='*60}\n")

    all_records = []
    best_val_loss = float("inf")

    for epoch in range(1, pcfg["epochs"] + 1):
        t0 = time.time()
        train_loss, train_accs = train_probes_one_epoch(
            probe_net, train_loader, criterion, optimizer, device)
        val_loss, val_accs, val_final_acc = evaluate_probes(
            probe_net, val_loader, criterion, device)
        elapsed = time.time() - t0

        record = {"epoch": epoch, "train_loss": round(train_loss, 4),
                  "val_loss": round(val_loss, 4), "val_final_acc": round(val_final_acc, 2)}
        for i, (ta, va) in enumerate(zip(train_accs, val_accs)):
            record[f"train_probe{i+1}_acc"] = round(ta, 2)
            record[f"val_probe{i+1}_acc"] = round(va, 2)
        record["time_s"] = round(elapsed, 1)
        all_records.append(record)

        probe_str = "  ".join([f"P{i+1}={va:.1f}%" for i, va in enumerate(val_accs)])
        print(f"Epoch {epoch:>2d}/{pcfg['epochs']}  │  loss={train_loss:.4f}/{val_loss:.4f}  │  "
              f"val: {probe_str}  final={val_final_acc:.1f}%  │  {elapsed:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                {"epoch": epoch, "probe_state_dict": probe_net.probes.state_dict(),
                 "val_probe_accs": val_accs, "val_final_acc": val_final_acc},
                save_dir=cfg["checkpoint"]["probe_save_dir"],
                filename=cfg["checkpoint"]["probe_filename"],
            )

    # Final test
    print(f"\n{'='*60}\n  Final Test Evaluation\n{'='*60}\n")
    best_ckpt = torch.load(
        os.path.join(cfg["checkpoint"]["probe_save_dir"], cfg["checkpoint"]["probe_filename"]),
        map_location=device, weights_only=False)
    probe_net.probes.load_state_dict(best_ckpt["probe_state_dict"])
    test_loss, test_probe_accs, test_final_acc = evaluate_probes(
        probe_net, test_loader, criterion, device)

    print("  Test Accuracies by Depth:")
    channels = [64, 128, 256, 512]
    for i, acc in enumerate(test_probe_accs):
        print(f"  Probe {i+1} (layer{i+1}, {channels[i]:>3d}-dim):  {acc:.2f}%")
    print(f"  Final classifier (512-dim):  {test_final_acc:.2f}%")

    all_accs = test_probe_accs + [test_final_acc]
    is_monotonic = all(all_accs[i] <= all_accs[i+1] for i in range(len(all_accs) - 1))
    print(f"  {'✓ Monotonic' if is_monotonic else '⚠ Not monotonic'}")

    results_dir = cfg["logging"]["log_dir"]
    os.makedirs(results_dir, exist_ok=True)

    with open(os.path.join(results_dir, "phase2_test_results.json"), "w") as f:
        json.dump({"probe_accuracies": {f"probe{i+1}": round(a, 2) for i, a in enumerate(test_probe_accs)},
                   "final_classifier_accuracy": round(test_final_acc, 2), "monotonic": is_monotonic}, f, indent=2)
    with open(os.path.join(results_dir, "phase2_training_log.json"), "w") as f:
        json.dump(all_records, f, indent=2)

    plot_probe_accuracies(test_probe_accs, test_final_acc,
                          os.path.join(results_dir, "probe_accuracy_vs_depth.png"))
    plot_probe_training_curves(all_records, os.path.join(results_dir, "probe_training_curves.png"))
    print(f"\n[probes] Phase 2 complete! All outputs in {results_dir}/")


if __name__ == "__main__":
    main()
