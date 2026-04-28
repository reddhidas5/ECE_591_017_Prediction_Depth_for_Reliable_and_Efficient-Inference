"""
verify_phase2.py — Sanity check for 4-probe setup.

Usage:
    python src/verify_phase2.py --config configs/phase2.yaml
"""

import argparse
import torch
import torch.nn as nn

from utils import set_seed, load_config, load_checkpoint, get_device
from datasets import get_cifar10_loaders
from model import build_model
from probes import ProbeNetwork


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/phase2.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()

    dcfg = cfg["data"]
    train_loader, _, _ = get_cifar10_loaders(
        data_dir=dcfg["data_dir"], batch_size=dcfg["batch_size"],
        val_split=dcfg["val_split"], num_workers=dcfg["num_workers"],
        pin_memory=dcfg["pin_memory"], mean=tuple(dcfg["mean"]),
        std=tuple(dcfg["std"]), seed=cfg["seed"],
    )
    images, labels = next(iter(train_loader))
    images, labels = images.to(device), labels.to(device)

    print("\n--- Check 1: Load backbone ---")
    backbone = build_model(num_classes=cfg["model"]["num_classes"])
    load_checkpoint(cfg["checkpoint"]["backbone_path"], backbone)
    backbone = backbone.to(device)
    print("  ✓ Backbone loaded\n")

    print("--- Check 2: Probe network (4 probes) ---")
    probe_net = ProbeNetwork(backbone, num_classes=cfg["model"]["num_classes"])
    probe_net = probe_net.to(device)
    backbone_trainable = sum(
        p.numel() for p in probe_net.backbone.parameters() if p.requires_grad)
    probe_trainable = sum(
        p.numel() for p in probe_net.probes.parameters() if p.requires_grad)
    assert backbone_trainable == 0
    print(f"  Backbone trainable: {backbone_trainable} (should be 0)")
    print(f"  Probe trainable:    {probe_trainable:,}")
    print("  ✓ Backbone frozen\n")

    print("--- Check 3: Forward pass ---")
    final_logits, probe_logits = probe_net(images)
    print(f"  Number of probes: {len(probe_logits)}  (expected 4)")
    assert len(probe_logits) == 4
    for i, logits in enumerate(probe_logits):
        print(f"  Probe {i+1} output: {logits.shape}")
        assert logits.shape == (dcfg["batch_size"], 10)
    print(f"  Final classifier: {final_logits.shape}")
    print("  ✓ All shapes correct\n")

    print("--- Check 4: Gradients ---")
    criterion = nn.CrossEntropyLoss()
    loss = sum(criterion(logits, labels) for logits in probe_logits)
    loss.backward()
    assert all(p.grad is not None for p in probe_net.probes.parameters())
    assert not any(p.grad is not None for p in probe_net.backbone.parameters())
    print("  ✓ Probe grads: YES  Backbone grads: NO\n")

    print("--- Check 5: get_all_predictions (5 points) ---")
    probe_net.zero_grad()
    all_preds = probe_net.get_all_predictions(images)
    print(f"  Total prediction points: {len(all_preds)}  (expected 5)")
    assert len(all_preds) == 5
    print("  ✓ get_all_predictions OK\n")

    print("=" * 50)
    print("  ALL CHECKS PASSED — ready to train probes!")
    print("  Run:  python src/train_probes.py --config configs/phase2.yaml")
    print("=" * 50)


if __name__ == "__main__":
    main()
