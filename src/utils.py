"""
utils.py — Reproducibility, checkpointing, and logging helpers.
"""

import os
import random
import json
import csv
from pathlib import Path

import numpy as np
import torch
import yaml


# ------------------------------------------------------------------ #
#  Reproducibility
# ------------------------------------------------------------------ #

def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[utils] Random seed set to {seed}")


# ------------------------------------------------------------------ #
#  Config
# ------------------------------------------------------------------ #

def load_config(path: str) -> dict:
    """Load a YAML config file."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


# ------------------------------------------------------------------ #
#  Checkpointing
# ------------------------------------------------------------------ #

def save_checkpoint(state: dict, save_dir: str, filename: str = "best_model.pth"):
    """Save model checkpoint."""
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    torch.save(state, filepath)
    print(f"[utils] Checkpoint saved → {filepath}")


def load_checkpoint(path: str, model, optimizer=None):
    """Load model (and optionally optimizer) from checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    print(f"[utils] Loaded checkpoint from {path}  (epoch {ckpt.get('epoch', '?')})")
    return ckpt


# ------------------------------------------------------------------ #
#  Logging
# ------------------------------------------------------------------ #

class TrainingLogger:
    """Logs per-epoch metrics to a CSV file and prints to console."""

    def __init__(self, log_dir: str, filename: str = "training_log.csv"):
        os.makedirs(log_dir, exist_ok=True)
        self.filepath = os.path.join(log_dir, filename)
        self.records = []
        self._header_written = False

    def log(self, record: dict):
        """Append one epoch record."""
        self.records.append(record)

        # Write / append to CSV
        mode = "a" if self._header_written else "w"
        with open(self.filepath, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=record.keys())
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
            writer.writerow(record)

    def save_json(self, filename: str = "training_log.json"):
        """Also dump all records as JSON (handy for plotting)."""
        path = os.path.join(os.path.dirname(self.filepath), filename)
        with open(path, "w") as f:
            json.dump(self.records, f, indent=2)
        print(f"[utils] JSON log saved → {path}")


# ------------------------------------------------------------------ #
#  Misc
# ------------------------------------------------------------------ #

class AverageMeter:
    """Tracks running mean of a value (loss, accuracy, etc.)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def get_device():
    """Return the best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[utils] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[utils] Using CPU")
    return device
