"""
verify_setup.py — Quick sanity check (4-probe setup).

Usage:
    python src/verify_setup.py --config configs/phase1.yaml
"""

import argparse
import torch
import torch.nn as nn

from utils import set_seed, load_config, get_device
from datasets import get_cifar10_loaders
from model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/phase1.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()

    print("\n--- Check 1: Data loaders ---")
    dcfg = cfg["data"]
    train_loader, val_loader, test_loader = get_cifar10_loaders(
        data_dir=dcfg["data_dir"], batch_size=dcfg["batch_size"],
        val_split=dcfg["val_split"], num_workers=dcfg["num_workers"],
        pin_memory=dcfg["pin_memory"], mean=tuple(dcfg["mean"]),
        std=tuple(dcfg["std"]), seed=cfg["seed"],
    )
    images, labels = next(iter(train_loader))
    print(f"  Batch shape: {images.shape}  Labels shape: {labels.shape}")
    assert images.shape == (dcfg["batch_size"], 3, 32, 32)
    print("  ✓ Data loaders OK\n")

    print("--- Check 2: Model ---")
    model = build_model(num_classes=cfg["model"]["num_classes"])
    model = model.to(device)
    images = images.to(device)
    labels = labels.to(device)
    logits = model(images)
    assert logits.shape == (dcfg["batch_size"], 10)
    print("  ✓ Forward pass OK\n")

    print("--- Check 3: Backward pass ---")
    criterion = nn.CrossEntropyLoss()
    loss = criterion(logits, labels)
    loss.backward()
    print(f"  Loss: {loss.item():.4f}")
    print("  ✓ Backward pass OK\n")

    print("--- Check 4: Intermediate features (4 layers) ---")
    model.zero_grad()
    logits2, features = model.forward_features(images)
    print(f"  Number of feature maps: {len(features)}  (expected 4)")
    assert len(features) == 4
    expected_shapes = [
        (dcfg["batch_size"], 64, 32, 32),
        (dcfg["batch_size"], 128, 16, 16),
        (dcfg["batch_size"], 256, 8, 8),
        (dcfg["batch_size"], 512, 4, 4),
    ]
    for i, (feat, exp) in enumerate(zip(features, expected_shapes)):
        print(f"  layer{i+1}: {feat.shape}")
        assert feat.shape == exp
    assert torch.allclose(logits, logits2, atol=1e-5)
    print("  ✓ Intermediate features OK\n")

    print("=" * 50)
    print("  ALL CHECKS PASSED — ready to train!")
    print("  Run:  python src/train.py --config configs/phase1.yaml")
    print("=" * 50)


if __name__ == "__main__":
    main()
