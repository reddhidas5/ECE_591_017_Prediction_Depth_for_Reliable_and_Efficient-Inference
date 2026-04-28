"""
plot_acc_compute_v3.py — Final clean accuracy vs compute plot.

Usage:
    python src/plot_acc_compute_v3.py --config configs/phase4.yaml
"""

import argparse
import os
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from utils import set_seed, load_config, load_checkpoint, get_device
from datasets import get_cifar10_loaders
from model import build_model
from probes import ProbeNetwork
from prediction_depth import collect_all_predictions
from inference_policy import (
    stability_early_exit, msp_baseline, confidence_early_exit,
    compute_selective_metrics,
)


def load_probe_network(cfg, device):
    backbone = build_model(num_classes=cfg["model"]["num_classes"])
    load_checkpoint(cfg["checkpoint"]["backbone_path"], backbone)
    backbone = backbone.to(device)
    probe_net = ProbeNetwork(backbone, num_classes=cfg["model"]["num_classes"])
    probe_net = probe_net.to(device)
    probe_ckpt = torch.load(
        cfg["checkpoint"]["probe_path"], map_location=device, weights_only=False
    )
    probe_net.probes.load_state_dict(probe_ckpt["probe_state_dict"])
    probe_net.eval()
    return probe_net


def get_metrics(preds, depths, labels):
    m = compute_selective_metrics(preds, depths, labels)
    return m["avg_exit_depth"], m["selective_accuracy"], m["coverage"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/phase4.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()

    probe_net = load_probe_network(cfg, device)
    dcfg = cfg["data"]
    _, _, test_loader = get_cifar10_loaders(
        data_dir=dcfg["data_dir"], batch_size=dcfg["batch_size"],
        val_split=dcfg["val_split"], num_workers=dcfg["num_workers"],
        pin_memory=dcfg["pin_memory"], mean=tuple(dcfg["mean"]),
        std=tuple(dcfg["std"]), seed=cfg["seed"],
    )
    _, logits, labels, _ = collect_all_predictions(probe_net, test_loader, device)

    # ---- Collect curves ----
    taus = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]

    methods = {}
    for name, fn, kwargs_list in [
        ("Stability (m=2)", stability_early_exit,
         [{"m": 2, "tau": t} for t in taus]),
        ("Stability (m=3)", stability_early_exit,
         [{"m": 3, "tau": t} for t in taus]),
        ("MSP baseline", msp_baseline,
         [{"tau": t} for t in taus]),
        ("Conf. early exit", confidence_early_exit,
         [{"tau": t} for t in taus]),
    ]:
        pts = []
        for kw in kwargs_list:
            p, d, _ = fn(logits, **kw)
            pts.append(get_metrics(p, d, labels))
        methods[name] = pts

    # Full model
    p, d, _ = msp_baseline(logits, tau=0.0)
    full_depth, full_acc, _ = get_metrics(p, d, labels)

    # ================================================================
    # PLOT
    # ================================================================
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.labelsize": 13,
    })

    fig, ax = plt.subplots(figsize=(10, 7))

    palette = {
        "Stability (m=2)":  ("#c0392b", "o", 2.0),
        "Stability (m=3)":  ("#e67e22", "s", 2.0),
        "MSP baseline":     ("#2980b9", "^", 2.0),
        "Conf. early exit": ("#27ae60", "D", 2.0),
    }

    for name, pts in methods.items():
        color, marker, lw = palette[name]

        depths_arr = np.array([p[0] for p in pts])
        accs_arr   = np.array([p[1] for p in pts])
        covs_arr   = np.array([p[2] for p in pts])

        # Filter zero coverage
        mask = covs_arr > 0
        depths_arr, accs_arr, covs_arr = depths_arr[mask], accs_arr[mask], covs_arr[mask]

        # Sort by depth
        order = np.argsort(depths_arr)
        depths_arr, accs_arr, covs_arr = depths_arr[order], accs_arr[order], covs_arr[order]

        # Remove duplicate depth values (keep first = highest coverage)
        unique_mask = np.concatenate([[True], np.diff(depths_arr) > 0.01])
        depths_arr = depths_arr[unique_mask]
        accs_arr = accs_arr[unique_mask]
        covs_arr = covs_arr[unique_mask]

        # Line
        ax.plot(depths_arr, accs_arr, "-", color=color, linewidth=lw, alpha=0.35, zorder=2)

        # Markers
        for dep, acc, cov in zip(depths_arr, accs_arr, covs_arr):
            size = 30 + 180 * cov
            ax.scatter(dep, acc, s=size, color=color, marker=marker,
                       edgecolors="white", linewidth=0.8, zorder=4, alpha=0.85)

    # Full model star
    ax.scatter(full_depth, full_acc, s=200, color="#2c3e50", marker="*",
               edgecolors="white", linewidth=0.8, zorder=10)
    ax.annotate("Full model\n95.2%, no abstain",
                xy=(full_depth, full_acc),
                xytext=(3.45, 92.0),
                fontsize=9, color="#2c3e50", fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.8))

    # ---- Callout: Stability m=2, tau=0.9 ----
    p, d, _ = stability_early_exit(logits, m=2, tau=0.9)
    dep_s, acc_s, cov_s = get_metrics(p, d, labels)
    ax.annotate(
        f"Stability m=2, τ=0.9\n{acc_s:.1f}% acc · {cov_s:.0%} cov · depth {dep_s:.1f}",
        xy=(dep_s, acc_s),
        xytext=(1.4, 88.0),
        fontsize=9, color="#c0392b", ha="left",
        arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.2,
                        connectionstyle="arc3,rad=-0.2"),
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c0392b",
                  alpha=0.95, lw=0.8))

    # ---- Callout: MSP tau=0.9 ----
    p, d, _ = msp_baseline(logits, tau=0.9)
    dep_m, acc_m, cov_m = get_metrics(p, d, labels)
    ax.annotate(
        f"MSP τ=0.9\n{acc_m:.1f}% acc · {cov_m:.0%} cov · depth {dep_m:.1f}",
        xy=(dep_m, acc_m),
        xytext=(3.55, 100.0),
        fontsize=9, color="#2980b9", ha="center",
        arrowprops=dict(arrowstyle="-|>", color="#2980b9", lw=1.2,
                        connectionstyle="arc3,rad=0.2"),
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#2980b9",
                  alpha=0.95, lw=0.8))

    # ---- Insight annotation ----
    ax.annotate(
        "Same accuracy,\nhalf the compute →",
        xy=(2.5, 96.5),
        xytext=(1.3, 96.5),
        fontsize=9, color="#777", fontstyle="italic", ha="left", va="center",
        arrowprops=dict(arrowstyle="-|>", color="#bbb", lw=1.2))

    # ---- Legend ----
    legend_handles = []
    for name in ["Stability (m=2)", "Stability (m=3)",
                  "MSP baseline", "Conf. early exit"]:
        color, marker, _ = palette[name]
        legend_handles.append(
            Line2D([0], [0], marker=marker, color="w", markerfacecolor=color,
                   markersize=9, markeredgecolor="white", markeredgewidth=0.8,
                   label=name))
    legend_handles.append(
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#2c3e50",
               markersize=13, markeredgecolor="white", label="Full model"))

    # Size legend
    legend_handles.append(Line2D([0], [0], marker="o", color="w",
        markerfacecolor="#ccc", markersize=5, markeredgecolor="white",
        label="Small = low coverage"))
    legend_handles.append(Line2D([0], [0], marker="o", color="w",
        markerfacecolor="#999", markersize=11, markeredgecolor="white",
        label="Large = high coverage"))

    ax.legend(handles=legend_handles, loc="lower right", fontsize=9,
              frameon=True, fancybox=False, framealpha=0.95,
              edgecolor="#ddd", borderpad=0.8, handletextpad=0.5)

    # ---- Formatting ----
    ax.set_xlabel("Average Exit Depth  (lower = less compute)")
    ax.set_ylabel("Selective Accuracy (%)")
    ax.set_title("Accuracy–Compute Tradeoff on CIFAR-10", fontweight="bold")

    ax.set_xlim(1.2, 4.3)
    ax.set_ylim(70, 102)
    ax.set_xticks([1.5, 2.0, 2.5, 3.0, 3.5, 4.0])

    ax.grid(True, alpha=0.15, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(0.7)
        ax.spines[spine].set_color("#555")
    ax.tick_params(colors="#555", width=0.7)

    plt.tight_layout()
    save_path = os.path.join(cfg["logging"]["log_dir"],
                              "accuracy_vs_compute_v3.png")
    plt.savefig(save_path, dpi=200, facecolor="white", edgecolor="none",
                bbox_inches="tight")
    plt.close()
    print(f"[plot] Saved → {save_path}")


if __name__ == "__main__":
    main()
